"""Trainable environmental-health risk model with a transparent fallback score."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Settings, get_settings

DEFAULT_LIVE_FEATURES = [
    "us_aqi",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "carbon_monoxide",
    "age",
    "smoker",
    "asthma",
    "cardiovascular_disease",
]




def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Pandas scalars into JSON-serializable values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _truthy(value: Any) -> float:
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "yes", "y", "是"} else 0.0
    return 1.0 if bool(value) else 0.0


def risk_level_from_score(score: float) -> str:
    score = max(0.0, min(1.0, float(score)))
    if score < 0.20:
        return "low"
    if score < 0.40:
        return "moderate"
    if score < 0.70:
        return "high"
    return "very_high"


class RiskModelManager:
    """Train, persist, load, and run a tabular risk model."""

    def __init__(self, settings: Settings | None = None, model_path: str | Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_path = (
            Path(model_path).expanduser().resolve()
            if model_path
            else self.settings.resolved_risk_model_path
        )
        self.bundle: dict[str, Any] | None = None
        self.load_error: str | None = None
        if self.model_path.exists():
            self.load()

    @property
    def model_ready(self) -> bool:
        return self.bundle is not None

    def status(self) -> dict[str, Any]:
        return {
            "model_ready": self.model_ready,
            "model_path": str(self.model_path),
            "load_error": self.load_error,
            "metadata": _json_safe({k: v for k, v in (self.bundle or {}).items() if k != "pipeline"}),
        }

    def load(self) -> dict[str, Any]:
        """Load a locally exported joblib bundle."""

        try:
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or "pipeline" not in bundle:
                raise ValueError("The model file is not a valid platform bundle.")
            self.bundle = bundle
            self.load_error = None
            return bundle
        except Exception as exc:
            self.bundle = None
            self.load_error = str(exc)
            raise

    @staticmethod
    def _infer_task(target: pd.Series) -> Literal["classification", "regression"]:
        if (
            pd.api.types.is_bool_dtype(target)
            or pd.api.types.is_object_dtype(target)
            or isinstance(target.dtype, pd.CategoricalDtype)
        ):
            return "classification"
        unique_count = int(target.nunique(dropna=True))
        if unique_count <= max(20, int(len(target) * 0.05)):
            return "classification"
        return "regression"

    @staticmethod
    def _make_one_hot_encoder() -> OneHotEncoder:
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:  # compatibility with older scikit-learn
            return OneHotEncoder(handle_unknown="ignore", sparse=False)

    def train(
        self,
        dataframe: pd.DataFrame,
        target_column: str,
        feature_columns: list[str] | None = None,
        task: Literal["auto", "classification", "regression"] = "auto",
        positive_label: str | int | float | None = None,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train a Random Forest pipeline and save a self-contained joblib file."""

        if target_column not in dataframe.columns:
            raise ValueError(f"Target column '{target_column}' does not exist.")
        frame = dataframe.copy()
        frame = frame.loc[frame[target_column].notna()].reset_index(drop=True)
        if len(frame) < 10:
            raise ValueError("At least 10 rows with non-null targets are required for training.")

        features = feature_columns or [column for column in frame.columns if column != target_column]
        features = [column for column in features if column != target_column]
        missing = [column for column in features if column not in frame.columns]
        if missing:
            raise ValueError(f"Feature columns are missing: {missing}")
        if not features:
            raise ValueError("No feature columns were selected.")

        X = frame[features]
        y = frame[target_column]
        resolved_task = self._infer_task(y) if task == "auto" else task

        numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = [column for column in features if column not in numeric_columns]
        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if numeric_columns:
            transformers.append(
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_columns,
                )
            )
        if categorical_columns:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("one_hot", self._make_one_hot_encoder()),
                        ]
                    ),
                    categorical_columns,
                )
            )
        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

        if resolved_task == "classification":
            estimator = RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            estimator = RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            )
        pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])

        stratify = None
        if resolved_task == "classification":
            value_counts = y.value_counts()
            if len(value_counts) > 1 and int(value_counts.min()) >= 2:
                stratify = y
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=random_state,
            stratify=stratify,
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics: dict[str, float | int | str | None]
        classes: list[Any] = []
        resolved_positive_label: Any = positive_label
        if resolved_task == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
                "test_rows": int(len(y_test)),
            }
            classes = list(pipeline.named_steps["model"].classes_)
            if len(classes) == 2:
                if positive_label is None:
                    resolved_positive_label = classes[-1]
                else:
                    matching = [value for value in classes if str(value) == str(positive_label)]
                    if not matching:
                        raise ValueError(
                            f"positive_label={positive_label!r} is not one of the model classes {classes}."
                        )
                    resolved_positive_label = matching[0]
                try:
                    positive_index = classes.index(resolved_positive_label)
                    probabilities = pipeline.predict_proba(X_test)[:, positive_index]
                    metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
                except Exception:
                    metrics["roc_auc"] = None
        else:
            rmse = float(math.sqrt(mean_squared_error(y_test, predictions)))
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": rmse,
                "r2": float(r2_score(y_test, predictions)),
                "test_rows": int(len(y_test)),
            }

        self.bundle = {
            "bundle_version": "1.0",
            "platform_version": self.settings.app_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pipeline": pipeline,
            "task": resolved_task,
            "target_column": target_column,
            "feature_columns": features,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "classes": classes,
            "positive_label": resolved_positive_label,
            "target_min": _safe_float(y.min()) if resolved_task == "regression" else None,
            "target_max": _safe_float(y.max()) if resolved_task == "regression" else None,
            "metrics": metrics,
            "training_rows": int(len(frame)),
            "disclaimer": "Research screening model; not a clinical diagnosis or medical device.",
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.bundle, self.model_path)
        self.load_error = None
        return _json_safe(
            {key: value for key, value in self.bundle.items() if key != "pipeline"}
            | {"model_path": str(self.model_path)}
        )

    @staticmethod
    def _baseline_screening_score(features: dict[str, Any]) -> dict[str, Any]:
        """Transparent pre-training score; explicitly not a learned probability."""

        aqi = _safe_float(features.get("us_aqi"))
        pm25 = _safe_float(features.get("pm2_5") or features.get("PM25"))
        pm10 = _safe_float(features.get("pm10") or features.get("PM10"))
        age = _safe_float(features.get("age"), 40.0)
        vulnerable_age = 1.0 if age < 5 or age >= 65 else 0.0
        smoker = _truthy(features.get("smoker"))
        asthma = _truthy(features.get("asthma"))
        cardiovascular = _truthy(features.get("cardiovascular_disease"))

        # Coefficients create a monotonic screening score for demonstrations;
        # they are not fitted epidemiological effect estimates.
        logit = (
            -3.0
            + 0.012 * min(max(aqi, 0.0), 500.0)
            + 0.010 * min(max(pm25, 0.0), 500.0)
            + 0.003 * min(max(pm10, 0.0), 600.0)
            + 0.60 * vulnerable_age
            + 0.75 * smoker
            + 0.65 * asthma
            + 0.65 * cardiovascular
        )
        score = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        return {
            "method": "transparent_rule_based_screening_fallback",
            "risk_score": float(score),
            "risk_level": risk_level_from_score(score),
            "calibrated_probability": False,
            "inputs_used": {
                "us_aqi": aqi,
                "pm2_5": pm25,
                "pm10": pm10,
                "age": age,
                "smoker": smoker,
                "asthma": asthma,
                "cardiovascular_disease": cardiovascular,
            },
            "disclaimer": (
                "This fallback is an engineering demonstration, not a validated disease-risk model. "
                "Train on an appropriate labeled dataset before decision use."
            ),
        }

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        """Predict with the trained model, or return a clearly marked fallback score."""

        if not self.model_ready:
            return self._baseline_screening_score(features)
        assert self.bundle is not None
        pipeline: Pipeline = self.bundle["pipeline"]
        feature_columns: list[str] = self.bundle["feature_columns"]
        row = {column: features.get(column) for column in feature_columns}
        frame = pd.DataFrame([row], columns=feature_columns)
        prediction = pipeline.predict(frame)[0]

        if self.bundle["task"] == "classification":
            classes = list(self.bundle.get("classes") or [])
            probability_map: dict[str, float] = {}
            risk_score: float
            if hasattr(pipeline, "predict_proba"):
                probabilities = pipeline.predict_proba(frame)[0]
                probability_map = {
                    str(label): float(probability)
                    for label, probability in zip(classes, probabilities, strict=False)
                }
                positive_label = self.bundle.get("positive_label")
                positive_index = next(
                    (index for index, label in enumerate(classes) if str(label) == str(positive_label)),
                    int(np.argmax(probabilities)),
                )
                risk_score = float(probabilities[positive_index])
            else:
                risk_score = 1.0 if str(prediction) == str(self.bundle.get("positive_label")) else 0.0
            return {
                "method": "trained_classification_model",
                "prediction": prediction.item() if hasattr(prediction, "item") else prediction,
                "probabilities": probability_map,
                "risk_score": risk_score,
                "risk_level": risk_level_from_score(risk_score),
                "calibrated_probability": False,
                "model_metadata": _json_safe({k: v for k, v in self.bundle.items() if k != "pipeline"}),
            }

        value = float(prediction)
        target_min = _safe_float(self.bundle.get("target_min"))
        target_max = _safe_float(self.bundle.get("target_max"), target_min + 1.0)
        denominator = max(1e-12, target_max - target_min)
        normalized = max(0.0, min(1.0, (value - target_min) / denominator))
        return {
            "method": "trained_regression_model",
            "prediction": value,
            "risk_score": normalized,
            "risk_level": risk_level_from_score(normalized),
            "calibrated_probability": False,
            "model_metadata": _json_safe({k: v for k, v in self.bundle.items() if k != "pipeline"}),
        }

    @staticmethod
    def merge_live_aqi_features(
        aqi_payload: dict[str, Any] | None,
        supplied_features: dict[str, Any] | None = None,
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Flatten Open-Meteo current values and user profile into one model row."""

        merged: dict[str, Any] = {}
        if aqi_payload:
            merged.update(aqi_payload.get("current") or {})
        merged.update(supplied_features or {})
        merged.update(profile or {})
        return merged
