from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ehai.literature import LocalDocumentParser
from ehai.main import app
from ehai.ner import PubMedBERTNER
from ehai.relations import PollutantDiseaseRelationExtractor
from ehai.risk import RiskModelManager
from ehai.training import compute_ner_metrics, make_demo_risk_dataset


def test_long_text_ner_and_relation_extraction() -> None:
    text = "Long-term PM2.5 exposure is associated with asthma and lung cancer."
    ner_output = PubMedBERTNER().extract(text)
    labels = {(item["normalized_text"], item["label"]) for item in ner_output["entities"]}
    assert ("pm2.5", "POLLUTANT") in labels
    assert ("asthma", "DISEASE") in labels

    relations = PollutantDiseaseRelationExtractor().extract(text, ner_output["entities"])
    assert {item.disease for item in relations} == {"asthma", "lung cancer"}
    assert all("PM2.5" in item.sentence for item in relations)


def test_local_xml_parser_keeps_body_and_references(tmp_path: Path) -> None:
    xml = """
    <article>
      <front><article-meta><title-group><article-title>Test article</article-title></title-group>
      <abstract><p>Abstract text.</p></abstract></article-meta></front>
      <body><sec><title>Methods</title><p>Complete body text.</p>
      <table-wrap><caption><p>Table caption.</p></caption><table><tr><td>Cell value</td></tr></table></table-wrap>
      </sec></body>
      <back><ref-list><ref><mixed-citation>Reference text.</mixed-citation></ref></ref-list></back>
    </article>
    """
    path = tmp_path / "article.nxml"
    path.write_text(xml, encoding="utf-8")
    record = LocalDocumentParser().parse(path)
    assert record.full_text_available is True
    assert "Complete body text" in record.full_text
    assert "Table caption" in record.full_text
    assert "Cell value" in record.full_text
    assert "Reference text" in record.full_text


def test_risk_model_training_export_and_prediction(tmp_path: Path) -> None:
    model_path = tmp_path / "risk.joblib"
    manager = RiskModelManager(model_path=model_path)
    frame = make_demo_risk_dataset(rows=300)
    result = manager.train(frame, target_column="target", positive_label=1)
    assert model_path.exists()
    assert result["task"] == "classification"
    prediction = manager.predict(
        {
            "us_aqi": 140,
            "pm2_5": 55,
            "pm10": 90,
            "age": 70,
            "smoker": 0,
            "asthma": 1,
            "cardiovascular_disease": 0,
        }
    )
    assert prediction["method"] == "trained_classification_model"
    assert 0.0 <= prediction["risk_score"] <= 1.0


def test_fastapi_root_and_health() -> None:
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["version"] == "9.1.0"
        health = client.get("/health")
        assert health.status_code == 200
        assert "ner" in health.json()


def test_internal_ner_metrics_remove_legacy_seqeval_dependency() -> None:
    references = [["B-POLLUTANT", "O", "B-DISEASE", "I-DISEASE"]]
    predictions = [["B-POLLUTANT", "O", "B-DISEASE", "I-DISEASE"]]
    metrics = compute_ner_metrics(references, predictions)
    assert metrics == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "accuracy": 1.0}


def test_internal_ner_metrics_detect_boundary_errors() -> None:
    references = [["B-DISEASE", "I-DISEASE", "O"]]
    predictions = [["B-DISEASE", "O", "O"]]
    metrics = compute_ner_metrics(references, predictions)
    assert metrics["f1"] == 0.0
    assert 0.0 < metrics["accuracy"] < 1.0
