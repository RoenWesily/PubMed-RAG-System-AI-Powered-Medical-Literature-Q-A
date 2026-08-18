"""PubMed/PMC full-text retrieval and local document parsing.

PubMed records are bibliographic records and may contain only an abstract.  This
module therefore resolves PubMed IDs to PubMed Central IDs and retrieves the full
JATS XML article whenever it is available.  By default, abstract-only records are
not silently presented as full text.
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
import time
from pathlib import Path
from typing import Iterable

import requests
from lxml import etree
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import Settings, get_settings
from .schemas import ArticleRecord

LOGGER = logging.getLogger(__name__)
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _clean_text(value: str | None) -> str:
    """Collapse XML/PDF whitespace while preserving readable text."""

    if not value:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _node_text(node: etree._Element | None) -> str:
    """Return all descendant text from an XML element."""

    if node is None:
        return ""
    return _clean_text(" ".join(node.itertext()))


def _first(nodes: list[etree._Element]) -> etree._Element | None:
    return nodes[0] if nodes else None


class PubMedFullTextClient:
    """NCBI E-utilities client focused on complete PMC article text."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.session = requests.Session()
        retry = Retry(
            total=self.settings.ncbi_max_retries,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
            respect_retry_after_header=True,
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self._last_request_at = 0.0

    def _rate_limit(self) -> None:
        """Respect NCBI's lower request rate when no API key is configured."""

        min_interval = 0.11 if self.settings.ncbi_api_key else 0.34
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

    def _request(self, endpoint: str, params: dict | list[tuple[str, str]]) -> requests.Response:
        self._rate_limit()
        common = {
            "tool": self.settings.ncbi_tool,
            "email": self.settings.ncbi_email,
        }
        if self.settings.ncbi_api_key:
            common["api_key"] = self.settings.ncbi_api_key

        # ``params`` can be a list when the same key, such as ``id``, repeats.
        if isinstance(params, list):
            merged: dict | list[tuple[str, str]] = params + list(common.items())
        else:
            merged = {**params, **common}

        response = self.session.get(
            f"{EUTILS_BASE}/{endpoint}",
            params=merged,
            timeout=self.settings.ncbi_timeout_seconds,
        )
        self._last_request_at = time.monotonic()
        response.raise_for_status()
        return response

    def search_pubmed(self, query: str, max_results: int | None = None) -> list[str]:
        """Search PubMed and return PMIDs ordered by NCBI relevance."""

        max_results = max_results or self.settings.pubmed_default_max_results
        response = self._request(
            "esearch.fcgi",
            {
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": int(max_results),
                "sort": "relevance",
            },
        )
        payload = response.json()
        return [str(item) for item in payload.get("esearchresult", {}).get("idlist", [])]

    def fetch_pubmed_metadata(self, pmids: Iterable[str]) -> list[ArticleRecord]:
        """Fetch bibliographic metadata without mislabeling abstracts as full text."""

        ids = [str(item).strip() for item in pmids if str(item).strip()]
        if not ids:
            return []
        response = self._request(
            "efetch.fcgi",
            {
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "xml",
            },
        )
        root = etree.fromstring(response.content)
        records: list[ArticleRecord] = []

        for item in root.xpath(".//*[local-name()='PubmedArticle']"):
            pmid = _node_text(_first(item.xpath(".//*[local-name()='PMID']"))) or None
            title = _node_text(_first(item.xpath(".//*[local-name()='ArticleTitle']")))

            abstract_parts: list[str] = []
            for abstract_node in item.xpath(".//*[local-name()='AbstractText']"):
                label = abstract_node.get("Label") or abstract_node.get("NlmCategory")
                text = _node_text(abstract_node)
                if text:
                    abstract_parts.append(f"{label}: {text}" if label else text)
            abstract = "\n".join(abstract_parts)

            journal = _node_text(_first(item.xpath(".//*[local-name()='Journal']/*[local-name()='Title']")))
            year_text = _node_text(
                _first(
                    item.xpath(
                        ".//*[local-name()='JournalIssue']/*[local-name()='PubDate']/*[local-name()='Year']"
                    )
                )
            )
            if not year_text:
                medline_date = _node_text(
                    _first(
                        item.xpath(
                            ".//*[local-name()='JournalIssue']/*[local-name()='PubDate']/*[local-name()='MedlineDate']"
                        )
                    )
                )
                year_match = re.search(r"\b(19|20)\d{2}\b", medline_date)
                year_text = year_match.group(0) if year_match else ""
            year = int(year_text) if year_text.isdigit() else None

            authors: list[str] = []
            for author in item.xpath(".//*[local-name()='AuthorList']/*[local-name()='Author']"):
                collective = _node_text(_first(author.xpath("./*[local-name()='CollectiveName']")))
                if collective:
                    authors.append(collective)
                    continue
                last = _node_text(_first(author.xpath("./*[local-name()='LastName']")))
                initials = _node_text(_first(author.xpath("./*[local-name()='Initials']")))
                name = _clean_text(f"{last} {initials}")
                if name:
                    authors.append(name)

            doi: str | None = None
            pmcid: str | None = None
            for identifier in item.xpath(".//*[local-name()='ArticleId']"):
                kind = (identifier.get("IdType") or "").lower()
                value = _node_text(identifier)
                if kind == "doi":
                    doi = value or None
                elif kind == "pmc":
                    pmcid = value or None

            article_id = pmid or doi or hashlib.sha256(title.encode("utf-8")).hexdigest()[:20]
            warnings = []
            if not pmcid:
                warnings.append("No PMCID was present in the PubMed record; ELink resolution will be attempted.")

            records.append(
                ArticleRecord(
                    article_id=article_id,
                    pmid=pmid,
                    pmcid=pmcid,
                    doi=doi,
                    title=title,
                    journal=journal,
                    year=year,
                    authors=authors,
                    abstract=abstract,
                    sections={"abstract": abstract} if abstract else {},
                    full_text="",
                    full_text_available=False,
                    content_source="pubmed_metadata",
                    warnings=warnings,
                )
            )
        return records

    def link_pmids_to_pmc(self, pmids: Iterable[str]) -> dict[str, str]:
        """Resolve PMIDs to PMCIDs through the PubMed-to-PMC ELink relation."""

        mapping: dict[str, str] = {}
        for pmid in [str(item).strip() for item in pmids if str(item).strip()]:
            response = self._request(
                "elink.fcgi",
                {
                    "dbfrom": "pubmed",
                    "db": "pmc",
                    "id": pmid,
                    "retmode": "xml",
                    "linkname": "pubmed_pmc",
                },
            )
            root = etree.fromstring(response.content)
            link_ids = root.xpath(
                ".//*[local-name()='LinkSetDb'][*[local-name()='LinkName' and text()='pubmed_pmc']]"
                "/*[local-name()='Link']/*[local-name()='Id']/text()"
            )
            if link_ids:
                mapping[pmid] = f"PMC{str(link_ids[0]).strip()}"
        return mapping

    def fetch_pmc_full_text(self, pmcid: str) -> ArticleRecord:
        """Retrieve and parse the complete PMC JATS XML article."""

        normalized_pmcid = pmcid.upper().strip()
        numeric_id = re.sub(r"^PMC", "", normalized_pmcid)
        response = self._request(
            "efetch.fcgi",
            {"db": "pmc", "id": numeric_id, "retmode": "xml"},
        )
        parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False)
        root = etree.fromstring(response.content, parser=parser)
        article = _first(root.xpath(".//*[local-name()='article']")) or root

        title = _node_text(_first(article.xpath(".//*[local-name()='article-title']")))
        abstract = _node_text(_first(article.xpath(".//*[local-name()='abstract']")))
        body = _first(article.xpath(".//*[local-name()='body']"))
        back = _first(article.xpath(".//*[local-name()='back']"))
        body_text = _node_text(body)
        back_text = _node_text(back)

        # Capture top-level sections for downstream RAG while preserving the
        # full body, including nested sections, tables, and figure captions.
        sections: dict[str, str] = {}
        if abstract:
            sections["abstract"] = abstract
        if body is not None:
            for index, section in enumerate(body.xpath("./*[local-name()='sec']"), start=1):
                heading = _node_text(_first(section.xpath("./*[local-name()='title']")))
                key = heading or f"body_section_{index}"
                sections[key] = _node_text(section)
            if not sections or not body.xpath("./*[local-name()='sec']"):
                sections["body"] = body_text
        if back_text:
            sections["back_matter_and_references"] = back_text

        # Extract identifiers from the article XML itself.
        pmid = None
        doi = None
        resolved_pmcid = normalized_pmcid
        for identifier in article.xpath(".//*[local-name()='article-id']"):
            kind = (identifier.get("pub-id-type") or "").lower()
            value = _node_text(identifier)
            if kind == "pmid":
                pmid = value or None
            elif kind == "pmc":
                resolved_pmcid = value if value.upper().startswith("PMC") else f"PMC{value}"
            elif kind == "doi":
                doi = value or None

        journal = _node_text(_first(article.xpath(".//*[local-name()='journal-title']")))
        year_text = _node_text(
            _first(
                article.xpath(
                    ".//*[local-name()='pub-date']/*[local-name()='year']"
                )
            )
        )
        year = int(year_text) if year_text.isdigit() else None

        authors: list[str] = []
        for contrib in article.xpath(
            ".//*[local-name()='contrib' and (@contrib-type='author' or not(@contrib-type))]"
        ):
            surname = _node_text(_first(contrib.xpath(".//*[local-name()='surname']")))
            given = _node_text(_first(contrib.xpath(".//*[local-name()='given-names']")))
            collective = _node_text(_first(contrib.xpath(".//*[local-name()='collab']")))
            name = collective or _clean_text(f"{surname} {given}")
            if name and name not in authors:
                authors.append(name)

        license_text = _node_text(_first(article.xpath(".//*[local-name()='license']"))) or None
        complete_parts = [part for part in (title, abstract, body_text, back_text) if part]
        full_text = "\n\n".join(complete_parts)
        full_text_available = bool(body_text)
        warnings: list[str] = []
        if not full_text_available:
            warnings.append("PMC XML was retrieved but no article body was present.")

        return ArticleRecord(
            article_id=pmid or resolved_pmcid or doi or numeric_id,
            pmid=pmid,
            pmcid=resolved_pmcid,
            doi=doi,
            title=title,
            journal=journal,
            year=year,
            authors=authors,
            abstract=abstract,
            sections=sections,
            full_text=full_text,
            full_text_available=full_text_available,
            content_source="pmc_jats_full_text_xml",
            license_text=license_text,
            warnings=warnings,
        )

    def search_and_fetch_full_text(
        self,
        query: str,
        max_results: int | None = None,
        require_full_text: bool | None = None,
    ) -> list[ArticleRecord]:
        """Search PubMed and return complete PMC articles whenever available.

        When ``require_full_text`` is true, records without a complete PMC body
        are excluded instead of being replaced by their abstracts.
        """

        require_full_text = (
            self.settings.require_pmc_full_text
            if require_full_text is None
            else require_full_text
        )
        pmids = self.search_pubmed(query, max_results=max_results)
        metadata = self.fetch_pubmed_metadata(pmids)
        missing_links = [record.pmid for record in metadata if record.pmid and not record.pmcid]
        pmc_links = self.link_pmids_to_pmc(missing_links)

        results: list[ArticleRecord] = []
        for record in metadata:
            pmcid = record.pmcid or (pmc_links.get(record.pmid or ""))
            if not pmcid:
                record.warnings.append(
                    "No open PMC full text was found. The abstract was retained only as metadata."
                )
                if not require_full_text:
                    results.append(record)
                continue

            try:
                full = self.fetch_pmc_full_text(pmcid)
                # Prefer complete PMC fields, but retain PubMed metadata when the
                # JATS record omits a value.
                full.pmid = full.pmid or record.pmid
                full.doi = full.doi or record.doi
                full.title = full.title or record.title
                full.journal = full.journal or record.journal
                full.year = full.year or record.year
                full.authors = full.authors or record.authors
                full.abstract = full.abstract or record.abstract
                if full.full_text_available or not require_full_text:
                    results.append(full)
            except Exception as exc:  # one bad article should not abort a search
                LOGGER.exception("Failed to retrieve PMC full text for %s", pmcid)
                record.pmcid = pmcid
                record.warnings.append(f"PMC full-text retrieval failed: {exc}")
                if not require_full_text:
                    results.append(record)
        return results


class LocalDocumentParser:
    """Parse user-provided PDF, XML, text, or Markdown into complete text."""

    SUPPORTED_SUFFIXES = {".pdf", ".xml", ".nxml", ".txt", ".md"}

    def parse(self, path: str | Path) -> ArticleRecord:
        file_path = Path(path).expanduser().resolve()
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(file_path)
        suffix = file_path.suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            guessed = mimetypes.guess_type(file_path.name)[0]
            raise ValueError(f"Unsupported document type: {suffix or guessed or 'unknown'}")

        if suffix == ".pdf":
            full_text, sections, warnings = self._parse_pdf(file_path)
            source = "uploaded_pdf_full_text"
        elif suffix in {".xml", ".nxml"}:
            full_text, sections, warnings = self._parse_xml(file_path)
            source = "uploaded_xml_full_text"
        else:
            full_text = file_path.read_text(encoding="utf-8", errors="replace")
            sections = {"document": full_text}
            warnings = []
            source = "uploaded_text_full_text"

        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:24]
        return ArticleRecord(
            article_id=f"local-{digest}",
            title=file_path.stem,
            sections=sections,
            full_text=full_text,
            full_text_available=bool(full_text.strip()),
            content_source=source,
            warnings=warnings,
        )

    @staticmethod
    def _parse_pdf(path: Path) -> tuple[str, dict[str, str], list[str]]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages: list[str] = []
        warnings: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append(text)
            if not text.strip():
                warnings.append(
                    f"Page {index} contained no extractable text; scanned PDFs require an OCR pipeline."
                )
        sections = {f"page_{i}": text for i, text in enumerate(pages, start=1) if text.strip()}
        return "\n\n".join(pages), sections, warnings

    @staticmethod
    def _parse_xml(path: Path) -> tuple[str, dict[str, str], list[str]]:
        parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False)
        root = etree.parse(str(path), parser=parser).getroot()
        body = _first(root.xpath(".//*[local-name()='body']"))
        back = _first(root.xpath(".//*[local-name()='back']"))
        abstract = _node_text(_first(root.xpath(".//*[local-name()='abstract']")))
        title = _node_text(_first(root.xpath(".//*[local-name()='article-title']")))
        body_text = _node_text(body) if body is not None else _node_text(root)
        back_text = _node_text(back)
        sections = {
            key: value
            for key, value in {
                "title": title,
                "abstract": abstract,
                "body": body_text,
                "back_matter_and_references": back_text,
            }.items()
            if value
        }
        full_text = "\n\n".join(sections.values())
        warnings = [] if body is not None else ["No JATS body element was found; all XML text was extracted."]
        return full_text, sections, warnings
