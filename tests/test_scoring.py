import pickle
from pathlib import Path

import pandas as pd
import pytest

from app.config import get_settings
from app.scoring import ModelScorer


class DummyModel:
    def predict_proba(self, X, num_iteration=None):
        if len(X) == 1:
            return [[0.2, 0.8]]
        return [[0.2, 0.8], [0.7, 0.3]]

    def predict(self, X, pred_contrib=False, num_iteration=None):
        if pred_contrib:
            return [[0.0] * 26 for _ in range(len(X))]
        return [0.8 for _ in range(len(X))]


class InvalidModel:
    def predict_proba(self, X, num_iteration=None):
        return [[0.2, float("nan")]]


@pytest.fixture
def scorer(tmp_path):
    contract_path = tmp_path / "feature_contract.json"
    contract_path.write_text(Path("C:/Users/shobh/Downloads/azure_lt/models/feature_contract_v1_6.json").read_text(encoding="utf-8"), encoding="utf-8")
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(pickle.dumps(DummyModel()))

    settings = get_settings().model_copy(update={
        "model_path": model_path,
        "feature_contract_path": contract_path,
        "shap_enabled": True,
        "shap_table": "scoring.opm_shap",
        "shap_top_k": 1,
    })
    return ModelScorer(settings)


def make_feature_df():
    return pd.DataFrame(
        {
            "OrderSalesforceId": ["o1", "o1"],
            "ProviderSalesforceId": ["p1", "p2"],
            "InferenceRunId": ["run1", "run1"],
            "FeatureVersion": ["v1.3", "v1.3"],
            "ExplanationStatus": ["pending", "pending"],
            "EntryDate": ["2026-01-01", "2026-01-01"],
            "is_presented": [False, False],
            "assignment_type_match": [1.0, 0.0],
            "shift_type_match": [1.0, 0.0],
            "location_type_match": [1.0, 0.0],
            "locums_only": [0.0, 0.0],
            "geographic_preference_match": [1.0, 0.0],
            "active_license_state_match": [1.0, 0.0],
            "distance_from_job_miles": [10.0, 20.0],
            "cv_recency": [1.0, 0.0],
            "backdoor_recent": [0.0, 0.0],
            "present_history": [1.0, 0.0],
            "job_response": [0.0, 1.0],
            "board_certification_match": [1.0, 0.0],
            "imlc_flag": [1.0, 0.0],
            "order_daily_rate": [1000.0, 1000.0],
            "rate_vs_specialty_median": [1.0, 1.0],
            "rate_vs_historical_presents": [1.0, 1.0],
            "order_duration_days": [30.0, 45.0],
            "presented_short_duration_24m": [0.0, 0.0],
            "presented_long_duration_24m": [0.0, 0.0],
            "presented_outside_preferred_states_24m": [0.0, 0.0],
            "sf_task_count_12m": [0.0, 0.0],
            "axuall_years_experience": [10.0, 5.0],
            "axuall_procedure_count_12m": [5.0, 2.0],
            "axuall_diagnosis_count_12m": [7.0, 1.0],
            "specialty_match_tier": [1.0, 0.8],
            "risk_decision": ["None", "Approved"],
            "cred_status": ["Credentialed", "Not Credentialed"],
        }
    )


def test_score_assigns_sequential_ranks(scorer):
    result = scorer.score(
        make_feature_df(),
        {"p1": [], "p2": ["backdoor_recent"]},
        {"p1": "complete", "p2": "azure_sql_partial"},
    )

    assert list(result["ProviderSalesforceId"]) == ["p1", "p2"]
    assert list(result["ProviderRank"]) == [1, 2]
    assert result.loc[result["ProviderSalesforceId"] == "p2", "MissingFeatures"].iloc[0] == ["backdoor_recent"]
    assert result.loc[result["ProviderSalesforceId"] == "p2", "FeatureCompleteness"].iloc[0] == "azure_sql_partial"


def test_build_shap_dispatch_payload_limits_top_k(scorer):
    feature_df = make_feature_df()
    predictions_df = scorer.score(
        feature_df,
        {"p1": [], "p2": []},
        {"p1": "complete", "p2": "complete"},
    )

    payload = scorer.build_shap_dispatch_payload(feature_df, predictions_df)

    assert payload is not None
    assert payload.top_k == 1
    assert [row["ProviderSalesforceId"] for row in payload.rows] == ["p1"]


def test_validate_ready_runs_basic_inference(tmp_path):
    contract_path = tmp_path / "feature_contract.json"
    contract_path.write_text(Path("C:/Users/shobh/Downloads/azure_lt/models/feature_contract_v1_6.json").read_text(encoding="utf-8"), encoding="utf-8")
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(pickle.dumps(DummyModel()))

    settings = get_settings().model_copy(update={
        "model_path": model_path,
        "feature_contract_path": contract_path,
    })

    assert ModelScorer(settings).validate_ready() == "opm_lgbm_classifier_v1_6_2"


def test_validate_ready_fails_on_invalid_model_output(tmp_path):
    contract_path = tmp_path / "feature_contract.json"
    contract_path.write_text(Path("C:/Users/shobh/Downloads/azure_lt/models/feature_contract_v1_6.json").read_text(encoding="utf-8"), encoding="utf-8")
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(pickle.dumps(InvalidModel()))

    settings = get_settings().model_copy(update={
        "model_path": model_path,
        "feature_contract_path": contract_path,
    })

    with pytest.raises(ValueError):
        ModelScorer(settings).validate_ready()


def test_validate_ready_fails_when_model_missing(tmp_path):
    contract_path = tmp_path / "feature_contract.json"
    contract_path.write_text(Path("C:/Users/shobh/Downloads/azure_lt/models/feature_contract_v1_6.json").read_text(encoding="utf-8"), encoding="utf-8")

    settings = get_settings().model_copy(update={
        "model_path": tmp_path / "missing.pkl",
        "feature_contract_path": contract_path,
    })

    with pytest.raises(FileNotFoundError):
        ModelScorer(settings).validate_ready()
