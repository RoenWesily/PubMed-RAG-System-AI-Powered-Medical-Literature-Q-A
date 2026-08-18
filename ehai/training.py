"""Kaggle/local dataset ingestion and training utilities."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from .config import Settings, get_settings
from .risk import RiskModelManager

TABLE_SUFFIXES = {".csv", ".parquet", ".json", ".jsonl", ".xlsx", ".xls"}
TARGET_CANDIDATES = [
    "target",
    "label",
    "outcome",
    "risk",
    "risk_level",
    "disease",
    "case",
    "hospitalization",
    "mortality",
]


class KaggleDataManager:
    """Resolve datasets attached to Kaggle or downloaded through kagglehub."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def discover_table_files(root: str | Path) -> list[Path]:
        root_path = Path(root).expanduser().resolve()
        if root_path.is_file():
            return [root_path] if root_path.suffix.lower() in TABLE_SUFFIXES else []
        if not root_path.exists():
            return []
        return sorted(
            [path for path in root_path.rglob("*") if path.is_file() and path.suffix.lower() in TABLE_SUFFIXES],
            key=lambda path: (path.suffix.lower() != ".csv", path.name.lower()),
        )

    def download(self, dataset_handle: str) -> Path:
        """Download/attach a Kaggle dataset such as ``owner/dataset-name``."""

        if not dataset_handle.strip():
            raise ValueError("dataset_handle cannot be empty")
        import kagglehub

        return Path(kagglehub.dataset_download(dataset_handle.strip())).resolve()

    def resolve(
        self,
        dataset_handle: str | None = None,
        local_path: str | Path | None = None,
    ) -> Path:
        """Choose an explicit path, kagglehub download, or attached Kaggle input."""

        if local_path:
            path = Path(local_path).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            return path
        if dataset_handle:
            return self.download(dataset_handle)
        kaggle_input = Path("/kaggle/input")
        if kaggle_input.exists():
            files = self.discover_table_files(kaggle_input)
            if files:
                return files[0]
        raise ValueError(
            "No dataset source was found. Set a local path, a Kaggle dataset handle, "
            "or attach a table under /kaggle/input."
        )

    @staticmethod
    def load_table(path: str | Path) -> pd.DataFrame:
        """Load one supported table; a directory selects its first discovered table."""

        source = Path(path).expanduser().resolve()
        if source.is_dir():
            files = KaggleDataManager.discover_table_files(source)
            if not files:
                raise ValueError(f"No CSV/Parquet/JSON/Excel table found under {source}")
            source = files[0]
        suffix = source.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(source, low_memory=False)
        if suffix == ".parquet":
            return pd.read_parquet(source)
        if suffix == ".jsonl":
            return pd.read_json(source, lines=True)
        if suffix == ".json":
            try:
                return pd.read_json(source, lines=True)
            except ValueError:
                return pd.read_json(source)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(source)
        raise ValueError(f"Unsupported table type: {suffix}")

    @staticmethod
    def auto_detect_target(dataframe: pd.DataFrame) -> str:
        lower_map = {column.lower(): column for column in dataframe.columns}
        for candidate in TARGET_CANDIDATES:
            if candidate in lower_map:
                return lower_map[candidate]
        raise ValueError(
            "Could not infer the target column. Set TARGET_COLUMN explicitly. "
            f"Available columns: {list(dataframe.columns)}"
        )


def train_risk_from_source(
    source: str | Path,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    task: Literal["auto", "classification", "regression"] = "auto",
    positive_label: str | int | float | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Load a Kaggle/local table and train the deployable risk model."""

    manager = KaggleDataManager(settings)
    dataframe = manager.load_table(source)
    target = target_column or manager.auto_detect_target(dataframe)
    model = RiskModelManager(settings)
    result = model.train(
        dataframe=dataframe,
        target_column=target,
        feature_columns=feature_columns,
        task=task,
        positive_label=positive_label,
    )
    return {**result, "dataset_rows": int(len(dataframe)), "dataset_source": str(source)}


def make_demo_risk_dataset(rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Create synthetic data solely for verifying the training/export pipeline."""

    rng = np.random.default_rng(random_state)
    age = rng.integers(1, 90, size=rows)
    us_aqi = np.clip(rng.normal(90, 55, size=rows), 0, 400)
    pm25 = np.clip(us_aqi * 0.35 + rng.normal(0, 12, size=rows), 0, 300)
    pm10 = np.clip(us_aqi * 0.55 + rng.normal(0, 20, size=rows), 0, 500)
    smoker = rng.binomial(1, 0.22, size=rows)
    asthma = rng.binomial(1, 0.14, size=rows)
    cardiovascular = rng.binomial(1, 0.12, size=rows)
    vulnerable_age = ((age < 5) | (age >= 65)).astype(float)
    logit = (
        -3.1
        + 0.012 * us_aqi
        + 0.008 * pm25
        + 0.6 * vulnerable_age
        + 0.75 * smoker
        + 0.65 * asthma
        + 0.65 * cardiovascular
    )
    probability = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, probability)
    return pd.DataFrame(
        {
            "us_aqi": us_aqi,
            "pm2_5": pm25,
            "pm10": pm10,
            "age": age,
            "smoker": smoker,
            "asthma": asthma,
            "cardiovascular_disease": cardiovascular,
            "target": target,
        }
    )



def _split_ner_tag(label: str) -> tuple[str, str | None]:
    """Split a BIO/BILOU tag and tolerate plain entity labels.

    Examples: ``B-DISEASE`` -> (``B``, ``DISEASE``), ``O`` -> (``O``, None).
    Unknown prefixes are treated as a new entity rather than crashing training.
    """

    text = str(label).strip()
    if not text or text.upper() == "O":
        return "O", None
    if "-" not in text:
        return "B", text
    prefix, entity_type = text.split("-", 1)
    prefix = prefix.upper()
    if prefix not in {"B", "I", "E", "L", "S", "U"} or not entity_type:
        return "B", text
    return prefix, entity_type


def _entity_spans(labels: list[str]) -> set[tuple[str, int, int]]:
    """Convert one BIO/BILOU sequence to ``(type, start, end)`` entity spans."""

    spans: set[tuple[str, int, int]] = set()
    active_type: str | None = None
    active_start: int | None = None

    def close(end_index: int) -> None:
        nonlocal active_type, active_start
        if active_type is not None and active_start is not None:
            spans.add((active_type, active_start, end_index))
        active_type = None
        active_start = None

    for index, label in enumerate(labels):
        prefix, entity_type = _split_ner_tag(label)
        if prefix == "O" or entity_type is None:
            close(index)
            continue
        if prefix in {"S", "U"}:
            close(index)
            spans.add((entity_type, index, index + 1))
            continue
        if prefix == "B":
            close(index)
            active_type, active_start = entity_type, index
            continue
        if prefix == "I":
            if active_type != entity_type:
                # Tolerate malformed I-* tags by treating them as a new entity.
                close(index)
                active_type, active_start = entity_type, index
            continue
        if prefix in {"E", "L"}:
            if active_type == entity_type and active_start is not None:
                spans.add((entity_type, active_start, index + 1))
                active_type = None
                active_start = None
            else:
                close(index)
                spans.add((entity_type, index, index + 1))

    close(len(labels))
    return spans


def compute_ner_metrics(
    true_labels: list[list[str]],
    predicted_labels: list[list[str]],
) -> dict[str, float]:
    """Compute micro entity precision/recall/F1 plus token accuracy.

    This replaces the legacy ``seqeval`` setup.py dependency while preserving the
    entity-level metric semantics needed to select the best PubMedBERT checkpoint.
    """

    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must contain the same number of sequences")

    true_entities = 0
    predicted_entities = 0
    matched_entities = 0
    correct_tokens = 0
    total_tokens = 0

    for references, predictions in zip(true_labels, predicted_labels, strict=False):
        if len(references) != len(predictions):
            raise ValueError("Each true/predicted NER sequence must have equal length")
        reference_spans = _entity_spans(references)
        prediction_spans = _entity_spans(predictions)
        true_entities += len(reference_spans)
        predicted_entities += len(prediction_spans)
        matched_entities += len(reference_spans & prediction_spans)
        correct_tokens += sum(reference == prediction for reference, prediction in zip(references, predictions, strict=False))
        total_tokens += len(references)

    precision = matched_entities / predicted_entities if predicted_entities else 0.0
    recall = matched_entities / true_entities if true_entities else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = correct_tokens / total_tokens if total_tokens else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


class NERDatasetLoader:
    """Load common token/label formats for PubMedBERT NER fine-tuning."""

    @staticmethod
    def load(path: str | Path) -> list[dict[str, list[str]]]:
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        suffix = source.suffix.lower()
        if suffix in {".conll", ".txt"}:
            return NERDatasetLoader._load_conll(source)
        if suffix == ".csv":
            return NERDatasetLoader._load_csv(source)
        if suffix in {".json", ".jsonl"}:
            return NERDatasetLoader._load_json(source)
        raise ValueError("NER data must be CoNLL/TXT, CSV, JSON, or JSONL.")

    @staticmethod
    def _load_conll(path: Path) -> list[dict[str, list[str]]]:
        examples: list[dict[str, list[str]]] = []
        tokens: list[str] = []
        labels: list[str] = []
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
            line = raw_line.strip()
            if not line:
                if tokens:
                    examples.append({"tokens": tokens, "labels": labels})
                    tokens, labels = [], []
                continue
            if line.startswith("-DOCSTART-"):
                continue
            parts = re.split(r"\s+", line)
            if len(parts) < 2:
                continue
            tokens.append(parts[0])
            labels.append(parts[-1])
        return examples

    @staticmethod
    def _parse_list_cell(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value]
        text = str(value)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
        return [item for item in re.split(r"\s+", text.strip()) if item]

    @staticmethod
    def _load_csv(path: Path) -> list[dict[str, list[str]]]:
        frame = pd.read_csv(path, low_memory=False)
        lower_map = {column.lower(): column for column in frame.columns}
        if {"sentence_id", "token", "label"}.issubset(lower_map):
            sid = lower_map["sentence_id"]
            token_col = lower_map["token"]
            label_col = lower_map["label"]
            return [
                {
                    "tokens": group[token_col].astype(str).tolist(),
                    "labels": group[label_col].astype(str).tolist(),
                }
                for _, group in frame.groupby(sid, sort=False)
            ]
        token_col = lower_map.get("tokens")
        label_col = lower_map.get("labels") or lower_map.get("ner_tags")
        if token_col and label_col:
            examples = []
            for _, row in frame.iterrows():
                tokens = NERDatasetLoader._parse_list_cell(row[token_col])
                labels = NERDatasetLoader._parse_list_cell(row[label_col])
                if len(tokens) != len(labels):
                    raise ValueError("A CSV row has different token and label lengths.")
                examples.append({"tokens": tokens, "labels": labels})
            return examples
        raise ValueError(
            "CSV NER data must contain sentence_id/token/label columns or tokens/labels columns."
        )

    @staticmethod
    def _load_json(path: Path) -> list[dict[str, list[str]]]:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            records = payload if isinstance(payload, list) else payload.get("data") or payload.get("records") or []
        examples: list[dict[str, list[str]]] = []
        for record in records:
            tokens = record.get("tokens")
            labels = record.get("labels", record.get("ner_tags"))
            if not isinstance(tokens, list) or not isinstance(labels, list):
                raise ValueError("Each JSON NER record needs list fields: tokens and labels/ner_tags.")
            if any(isinstance(label, int) for label in labels):
                raise ValueError(
                    "Integer ner_tags need a label-name mapping. Convert them to BIO label strings first."
                )
            if len(tokens) != len(labels):
                raise ValueError("A JSON record has different token and label lengths.")
            examples.append(
                {"tokens": [str(item) for item in tokens], "labels": [str(item) for item in labels]}
            )
        return examples


def train_pubmedbert_ner(
    dataset_path: str | Path,
    output_dir: str | Path,
    base_model: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    epochs: float = 3.0,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    validation_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune PubMedBERT for BIO token classification and save it locally."""

    from datasets import Dataset
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    examples = NERDatasetLoader.load(dataset_path)
    if len(examples) < 5:
        raise ValueError("At least five labeled sentences are required for NER fine-tuning.")
    labels = sorted({label for example in examples for label in example["labels"]})
    if "O" in labels:
        labels = ["O"] + [label for label in labels if label != "O"]
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}

    dataset = Dataset.from_list(examples)
    split = dataset.train_test_split(
        test_size=max(1, int(round(len(dataset) * validation_ratio))),
        seed=seed,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)

    def tokenize_and_align(batch: dict[str, list]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["tokens"],
            truncation=True,
            max_length=512,
            is_split_into_words=True,
        )
        aligned_labels: list[list[int]] = []
        for batch_index, word_labels in enumerate(batch["labels"]):
            word_ids = encoded.word_ids(batch_index=batch_index)
            previous_word = None
            token_labels: list[int] = []
            for word_id in word_ids:
                if word_id is None:
                    token_labels.append(-100)
                elif word_id != previous_word:
                    token_labels.append(label2id[word_labels[word_id]])
                else:
                    # Ignore continuation wordpieces in the loss and metrics.
                    token_labels.append(-100)
                previous_word = word_id
            aligned_labels.append(token_labels)
        encoded["labels"] = aligned_labels
        return encoded

    tokenized = split.map(
        tokenize_and_align,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing and aligning BIO labels",
    )
    model = AutoModelForTokenClassification.from_pretrained(
        base_model,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def compute_metrics(evaluation_prediction) -> dict[str, float]:
        logits, label_ids = evaluation_prediction
        predicted_ids = np.argmax(logits, axis=-1)
        true_predictions: list[list[str]] = []
        true_labels: list[list[str]] = []
        for predictions, references in zip(predicted_ids, label_ids, strict=False):
            row_predictions: list[str] = []
            row_labels: list[str] = []
            for prediction, reference in zip(predictions, references, strict=False):
                if int(reference) == -100:
                    continue
                row_predictions.append(id2label[int(prediction)])
                row_labels.append(id2label[int(reference)])
            true_predictions.append(row_predictions)
            true_labels.append(row_labels)
        return compute_ner_metrics(true_labels, true_predictions)

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    argument_kwargs: dict[str, Any] = {
        "output_dir": str(output),
        "num_train_epochs": float(epochs),
        "per_device_train_batch_size": int(batch_size),
        "per_device_eval_batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "logging_steps": 20,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": [],
        "seed": seed,
        "save_total_limit": 2,
    }
    training_signature = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in training_signature:
        argument_kwargs["eval_strategy"] = "epoch"
    else:
        argument_kwargs["evaluation_strategy"] = "epoch"
    training_args = TrainingArguments(**argument_kwargs)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized["test"],
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    trainer_signature = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    train_output = trainer.train()
    evaluation = trainer.evaluate()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))

    metadata = {
        "base_model": base_model,
        "output_dir": str(output),
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "examples": len(examples),
        "train_examples": len(tokenized["train"]),
        "validation_examples": len(tokenized["test"]),
        "train_metrics": {key: float(value) for key, value in train_output.metrics.items() if isinstance(value, (int, float))},
        "evaluation_metrics": {key: float(value) for key, value in evaluation.items() if isinstance(value, (int, float))},
    }
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata
