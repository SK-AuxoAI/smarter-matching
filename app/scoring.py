from __future__ import annotations

import pickle
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import Settings
from app.features import FEATURE_COLS, load_feature_contract


@dataclass
class ScoreArtifacts:
    model: object
    contract: dict


@dataclass
class ShapDispatchPayload:
    inference_run_id: str
    order_id: str
    top_k: int
    rows: list[dict]


class ModelScorer:
    _process_artifact_cache: dict[tuple[str, str], ScoreArtifacts] = {}
    _process_artifact_cache_lock = threading.Lock()

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._artifacts: ScoreArtifacts | None = None

    def shap_ready(self) -> bool:
        return bool(self.settings.shap_enabled)

    def load(self) -> ScoreArtifacts:
        if self._artifacts is not None:
            return self._artifacts
        model_path = Path(self.settings.model_path)
        contract_path = Path(self.settings.feature_contract_path)
        cache_key = (str(model_path.resolve()), str(contract_path.resolve()))
        with self._process_artifact_cache_lock:
            cached = self._process_artifact_cache.get(cache_key)
        if cached is not None:
            self._artifacts = cached
            return cached
        if not model_path.exists():
            raise FileNotFoundError(str(model_path))
        if not contract_path.exists():
            raise FileNotFoundError(str(contract_path))
        with model_path.open("rb") as handle:
            model = pickle.load(handle)
        contract = load_feature_contract(str(contract_path))
        expected_count = len(contract.get("feature_cols", []))
        model_count = getattr(model, "n_features_in_", None)
        if model_count is not None and int(model_count) != expected_count:
            raise ValueError(
                f"Packaged model expects {model_count} features but contract defines {expected_count}: {model_path}"
            )
        self._artifacts = ScoreArtifacts(model=model, contract=contract)
        with self._process_artifact_cache_lock:
            self._process_artifact_cache[cache_key] = self._artifacts
        return self._artifacts

    def prepare_matrix(self, feature_df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
        artifacts = self.load()
        contract = artifacts.contract
        feature_cols = list(contract["feature_cols"])
        numeric_cols = list(contract["numeric_and_binary_cols"])
        categorical_cols = list(contract["categorical_cols"])
        missing = [column for column in feature_cols if column not in feature_df.columns]
        if missing:
            raise ValueError(f"Feature contract columns missing from generated features: {missing}")

        X = feature_df[feature_cols].copy()
        for column in numeric_cols:
            X[column] = pd.to_numeric(X[column], errors="coerce").astype("float32")
        for column in categorical_cols:
            cleaned = X[column].astype(object).fillna("Missing").astype(str).str.strip()
            cleaned = cleaned.replace({"": "Missing", "nan": "Missing", "None": "Missing", "null": "Missing"})
            categories = contract.get("categorical_categories", {}).get(column)
            if categories:
                X[column] = pd.Categorical(cleaned, categories=categories)
            else:
                X[column] = cleaned
        model_version = contract.get("business_model_version", contract.get("model_family", self.settings.model_version))
        feature_version = contract.get("feature_version", "unknown")
        return X, model_version, feature_version

    def score(
        self,
        feature_df: pd.DataFrame,
        missing_features_by_provider: dict[str, list[str]],
        feature_completeness_by_provider: dict[str, str],
    ) -> pd.DataFrame:
        artifacts = self.load()
        X, model_version, feature_version = self.prepare_matrix(feature_df)
        best_iteration = artifacts.contract.get("best_iteration")
        if best_iteration:
            probabilities = artifacts.model.predict_proba(X, num_iteration=int(best_iteration))
        else:
            probabilities = artifacts.model.predict_proba(X)
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim == 2:
            probabilities = probabilities[:, 1]
        if not np.isfinite(probabilities).all():
            raise ValueError("The champion model returned non-finite probabilities.")

        result = feature_df[["OrderSalesforceId", "ProviderSalesforceId"]].copy()
        result["InferenceRunId"] = feature_df["InferenceRunId"]
        result["PredictionScore"] = probabilities.astype(float)
        result["ProviderRank"] = result["PredictionScore"].rank(ascending=False, method="min").astype(int)
        result["ModelFamily"] = artifacts.contract.get("model_family", "opm_lightgbm")
        result["ModelVersion"] = model_version
        result["FeatureVersion"] = feature_version
        result["FeatureCompleteness"] = result["ProviderSalesforceId"].astype(str).map(lambda provider_id: feature_completeness_by_provider.get(provider_id, self.settings.feature_completeness_mode))
        result["MissingFeatures"] = result["ProviderSalesforceId"].astype(str).map(lambda provider_id: missing_features_by_provider.get(provider_id, []))
        result["CreatedAtUtc"] = datetime.now(timezone.utc).isoformat()
        result = result.sort_values(["PredictionScore", "ProviderSalesforceId"], ascending=[False, True]).reset_index(drop=True)
        result["ProviderRank"] = np.arange(1, len(result) + 1)
        return result

    def build_shap_dispatch_payload(
        self,
        feature_df: pd.DataFrame,
        predictions_df: pd.DataFrame,
        top_k: int | None = None,
    ) -> ShapDispatchPayload | None:
        if not self.shap_ready() or feature_df.empty or predictions_df.empty:
            return None
        top_k = max(0, int(self.settings.shap_top_k if top_k is None else top_k))
        if top_k == 0:
            return None
        top_predictions = predictions_df.nsmallest(top_k, columns=["ProviderRank"]).copy()
        join_keys = ["ProviderSalesforceId"]
        if "OrderSalesforceId" in feature_df.columns and "OrderSalesforceId" in top_predictions.columns:
            join_keys.append("OrderSalesforceId")
        top_features = feature_df.merge(
            top_predictions[join_keys + ["ProviderRank"]],
            on=join_keys,
            how="inner",
        )
        if top_features.empty:
            return None
        top_features = top_features.sort_values(["ProviderRank", "ProviderSalesforceId"]).reset_index(drop=True)
        X, _, _ = self.prepare_matrix(top_features)
        best_iteration = self.load().contract.get("best_iteration")
        kwargs = {"pred_contrib": True}
        if best_iteration:
            kwargs["num_iteration"] = int(best_iteration)
        contributions = np.asarray(self.load().model.predict(X, **kwargs), dtype=float)
        if contributions.ndim != 2 or contributions.shape[1] < len(FEATURE_COLS):
            return None
        rows = top_features.to_dict(orient="records")
        for row, values in zip(rows, contributions):
            row["ShapValues"] = {name: float(value) for name, value in zip(FEATURE_COLS, values[:len(FEATURE_COLS)])}
        return ShapDispatchPayload(
            inference_run_id=str(top_predictions["InferenceRunId"].iloc[0]),
            order_id=str(top_predictions["OrderSalesforceId"].iloc[0]),
            top_k=top_k,
            rows=rows,
        )

    def dispatch_shap_async(self, payload: ShapDispatchPayload, repository, persist: bool = False) -> list[dict]:
        shap_rows = []
        for row in payload.rows:
            provider_id = str(row["ProviderSalesforceId"])
            for feature_name in FEATURE_COLS:
                shap_values = row.get("ShapValues", {})
                shap_rows.append(
                    {
                        "InferenceRunId": payload.inference_run_id,
                        "OrderSalesforceId": str(row.get("OrderSalesforceId", payload.order_id)),
                        "ProviderSalesforceId": provider_id,
                        "FeatureName": feature_name,
                        "ShapValue": float(shap_values.get(feature_name, 0.0)),
                    }
                )
        if persist:
            repository.write_shap_job(shap_rows)
        return shap_rows

    def validate_ready(self) -> str:
        sample = pd.DataFrame([{column: ("Missing" if column in {"risk_decision", "cred_status"} else 0.0) for column in FEATURE_COLS}])
        X, model_version, _ = self.prepare_matrix(sample)
        artifacts = self.load()
        probabilities = artifacts.model.predict_proba(X)
        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim == 2:
            probabilities = probabilities[:, 1]
        if probabilities.shape[0] != 1 or not np.isfinite(probabilities).all():
            raise ValueError("Readiness validation failed for packaged model inference.")
        return model_version
