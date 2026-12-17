import sys
import types
from contextlib import nullcontext

import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.modules.setdefault("pyodbc", types.SimpleNamespace())

from app.main import app
import app.main as main_module
from app.repository import HistoricalBundle
from app.eligibility import create_candidate_pairs, create_provider_order_pairs


def test_order_and_provider_pair_builders_share_contract():
    order = pd.DataFrame([{
        "OrderSalesforceId": "o1",
        "EntryDate": "2026-01-01",
        "order_Specialty__c": "Cardiology",
    }])
    provider = pd.DataFrame([{
        "ProviderSalesforceId": "p1",
        "clin_Provider_Level__c": "MD",
    }])

    order_first = create_candidate_pairs(order, provider)
    provider_first = create_provider_order_pairs(provider, order)

    assert set(order_first.columns) == set(provider_first.columns)
    assert order_first.loc[0, "OrderSalesforceId"] == provider_first.loc[0, "OrderSalesforceId"]
    assert order_first.loc[0, "ProviderSalesforceId"] == provider_first.loc[0, "ProviderSalesforceId"]


class DummyRepository:
    fallback_repo = None
    force_from_settings = False

    def __init__(self, connection, settings, scenario="default"):
        self.connection = connection
        self.settings = settings
        self.scenario = scenario
        self.predictions_written = []
        self.timings_written = []
        self.filter_audits_written = []
        self.feature_audit_rows_written = []
        self.shap_jobs_written = []
        self.inference_results_written = []

    @classmethod
    def from_settings(cls, settings):
        if cls.fallback_repo is None:
            raise RuntimeError("fallback repo not configured")
        return cls.fallback_repo

    @classmethod
    def __getattr__(cls, name):
        if name == "from_settings" and cls.force_from_settings:
            return lambda settings: cls.fallback_repo
        raise AttributeError(name)

    def close(self):
        return None

    def __new__(cls, connection, settings, scenario="default"):
        if connection is not None and isinstance(connection, DummyRepository):
            return connection
        return super().__new__(cls)

    def load_order(self, order_id):
        return pd.DataFrame([
            {
                "OrderSalesforceId": order_id,
                "EntryDate": "2026-01-01T00:00:00Z",
                "order_Assignment_Type__c": "Locums",
                "order_Shift_Type__c": "Day",
                "order_Location_Type__c": "Onsite",
                "order_account_ShippingState": "TX",
                "order_Daily_Rate__c": 1000.0,
                "order_Specialty__c": "Cardiology",
                "order_Secondary_Specialty__c": "",
                "order_Board_Certification_Required__c": "Yes",
                "order_account_ShippingLatitude": 30.0,
                "order_account_ShippingLongitude": -97.0,
                "order_Provider_Level__c": "MD",
                "order_Provider_Title__c": "MD",
            }
        ])

    def load_clinicians(self):
        if self.scenario == "zero":
            return pd.DataFrame(
                columns=[
                    "ProviderSalesforceId", "RecordTypeName", "IsDeleted", "ProviderStatus", "PreferenceStatus", "ContactStatus",
                    "DoNotCall", "HasDeathCertificate", "HomePhone", "MobilePhone", "Email", "clin_Assignment_Type__c",
                    "clin_Shift_Type__c", "clin_Location_Type__c", "clin_Locums_Only__c", "clin_Geographic_Preferences__c",
                    "clin_Licensed_States__c", "clin_CV_Received_Date__c", "clin_NPI_Number__c", "clin_Board_Certified_Specialties__c",
                    "clin_Has_Had_LOQ__c", "clin_MailingLatitude", "clin_MailingLongitude", "clin_Provider_Level__c", "clin_Provider_Title__c",
                ]
            )
        return pd.DataFrame([
            {
                "ProviderSalesforceId": "p1",
                "RecordTypeName": "provider",
                "IsDeleted": False,
                "ProviderStatus": "Active",
                "PreferenceStatus": "Interested",
                "ContactStatus": "Active",
                "DoNotCall": False,
                "HasDeathCertificate": False,
                "HomePhone": "123",
                "MobilePhone": "",
                "Email": "p1@example.com",
                "clin_Assignment_Type__c": "Locums",
                "clin_Shift_Type__c": "Day",
                "clin_Location_Type__c": "Onsite",
                "clin_Locums_Only__c": False,
                "clin_Geographic_Preferences__c": "TX",
                "clin_Licensed_States__c": "TX",
                "clin_CV_Received_Date__c": "2025-12-01T00:00:00Z",
                "clin_NPI_Number__c": "npi1",
                "clin_Board_Certified_Specialties__c": "Cardiology",
                "clin_Has_Had_LOQ__c": "Yes",
                "clin_MailingLatitude": 30.1,
                "clin_MailingLongitude": -97.1,
                "clin_Provider_Level__c": "MD",
                "clin_Provider_Title__c": "MD",
            },
            {
                "ProviderSalesforceId": "p2",
                "RecordTypeName": "provider",
                "IsDeleted": False,
                "ProviderStatus": "Active",
                "PreferenceStatus": "Interested",
                "ContactStatus": "Active",
                "DoNotCall": False,
                "HasDeathCertificate": False,
                "HomePhone": "456",
                "MobilePhone": "",
                "Email": "p2@example.com",
                "clin_Assignment_Type__c": "Locums",
                "clin_Shift_Type__c": "Day",
                "clin_Location_Type__c": "Onsite",
                "clin_Locums_Only__c": False,
                "clin_Geographic_Preferences__c": "TX",
                "clin_Licensed_States__c": "TX",
                "clin_CV_Received_Date__c": "2024-01-01T00:00:00Z",
                "clin_NPI_Number__c": "npi2",
                "clin_Board_Certified_Specialties__c": "Cardiology",
                "clin_Has_Had_LOQ__c": "No",
                "clin_MailingLatitude": 31.0,
                "clin_MailingLongitude": -98.0,
                "clin_Provider_Level__c": "MD",
                "clin_Provider_Title__c": "MD",
            },
        ])

    def load_provider_specialties(self, provider_ids):
        if not provider_ids:
            return pd.DataFrame(columns=["ProviderSalesforceId", "Specialty__c", "Provider_Preference__c"])
        return pd.DataFrame([
            {"ProviderSalesforceId": provider_id, "Specialty__c": "Cardiology", "Provider_Preference__c": "Practicing"}
            for provider_id in provider_ids
        ])

    def load_clinician(self, provider_id):
        clinicians = self.load_clinicians()
        return clinicians.loc[clinicians["ProviderSalesforceId"].astype(str).eq(str(provider_id))].copy()

    def load_provider_orders(self, provider_df=None):
        if self.scenario == "provider_missing":
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "OrderSalesforceId": "o1",
                "EntryDate": "2026-01-01T00:00:00Z",
                "order_Assignment_Type__c": "Locums",
                "order_Shift_Type__c": "Day",
                "order_Location_Type__c": "Onsite",
                "order_account_ShippingState": "TX",
                "order_Daily_Rate__c": 1000.0,
                "order_Specialty__c": "Cardiology",
                "order_Secondary_Specialty__c": "",
                "order_Board_Certification_Required__c": "Yes",
                "order_account_ShippingLatitude": 30.0,
                "order_account_ShippingLongitude": -97.0,
                "order_Provider_Level__c": "MD",
                "order_Provider_Title__c": "MD",
            },
            {
                "OrderSalesforceId": "o2",
                "EntryDate": "2026-01-02T00:00:00Z",
                "order_Assignment_Type__c": "Locums",
                "order_Shift_Type__c": "Day",
                "order_Location_Type__c": "Onsite",
                "order_account_ShippingState": "TX",
                "order_Daily_Rate__c": 900.0,
                "order_Specialty__c": "Cardiology",
                "order_Secondary_Specialty__c": "",
                "order_Board_Certification_Required__c": "Yes",
                "order_account_ShippingLatitude": 30.0,
                "order_account_ShippingLongitude": -97.0,
                "order_Provider_Level__c": "MD",
                "order_Provider_Title__c": "MD",
            },
        ])

    def load_provider_order_history(self, provider_id, order_ids, order_dates, npi=None):
        return self.load_historical_bundle([provider_id], [npi] if npi else [])

    def validate_ready_tables(self):
        return {"source": [], "mapping": [], "output": []}

    def load_specialty_crosswalk(self):
        return pd.DataFrame(columns=["order_specialty_norm", "clinician_specialty_norm", "specialty_match_tier", "mapping_version", "is_active"])

    def load_mapping_table(self, table_name):
        return pd.DataFrame(columns=["order_token", "clinician_token", "relation"])

    def load_historical_bundle(self, provider_ids, npis):
        empty = pd.DataFrame()
        return HistoricalBundle(
            licenses=empty,
            training=empty,
            procedures=empty,
            diagnosis=empty,
            tasks=empty,
            risk_reviews=empty,
            credentialing=empty,
            presents=empty,
            orders=pd.DataFrame(columns=["Id", "Specialty__c", "CreatedDate", "Daily_Rate__c"]),
            job_responses=empty,
        )

    def write_predictions(self, predictions_df):
        if self.scenario == "fail_after_score":
            raise RuntimeError("prediction persistence failed")
        self.predictions_written.append(predictions_df.copy())

    def write_timings(self, timing_rows):
        self.timings_written.append(list(timing_rows))

    def write_filter_audits(self, filter_rows):
        self.filter_audits_written.append(list(filter_rows))

    def write_shap_job(self, shap_rows):
        self.shap_jobs_written.append(list(shap_rows))

    def write_inference_results(self, predictions_df, feature_df, shap_rows, feature_columns, **kwargs):
        self.inference_results_written.append({
            "predictions": predictions_df.copy(),
            "features": feature_df.copy(),
            "shap_rows": list(shap_rows),
            "kwargs": kwargs,
        })

    def update_inference_result_payloads(self, predictions_df, feature_df, shap_rows, additional_attributes_df, feature_columns, **kwargs):
        self.inference_results_written.append({
            "predictions": predictions_df.copy(),
            "features": feature_df.copy(),
            "shap_rows": list(shap_rows),
            "attributes": additional_attributes_df.copy(),
            "kwargs": kwargs,
        })


class DummyScorer:
    def __init__(self, shap_enabled=False, shap_top_k=100):
        self.loaded = False
        self.shap_enabled = shap_enabled
        self.shap_top_k = shap_top_k
        self.dispatch_calls = []

    def validate_ready(self):
        self.loaded = True
        return "opm_lgbm_classifier_v1_3"

    def score(self, feature_df, missing_features_by_provider, feature_completeness_by_provider):
        rows = []
        scores = {"p1": 0.9, "p2": 0.4}
        for provider_id in feature_df["ProviderSalesforceId"]:
            rows.append(
                {
                    "OrderSalesforceId": "o1",
                    "ProviderSalesforceId": provider_id,
                    "InferenceRunId": feature_df["InferenceRunId"].iloc[0],
                    "PredictionScore": scores[provider_id],
                    "ProviderRank": 0,
                    "ModelVersion": "opm_lgbm_classifier_v1_3",
                    "FeatureVersion": "v1.3",
                    "ExplanationStatus": "pending",
                    "FeatureCompleteness": feature_completeness_by_provider[provider_id],
                    "MissingFeatures": missing_features_by_provider[provider_id],
                    "CreatedAtUtc": "2026-01-01T00:00:00+00:00",
                }
            )
        result = pd.DataFrame(rows).sort_values(["PredictionScore", "ProviderSalesforceId"], ascending=[False, True]).reset_index(drop=True)
        result["ProviderRank"] = range(1, len(result) + 1)
        return result

    def build_shap_dispatch_payload(self, feature_df, predictions_df):
        if not self.shap_enabled:
            return None
        top_predictions = predictions_df.nsmallest(self.shap_top_k, columns=["ProviderRank"])
        payload_rows = feature_df[feature_df["ProviderSalesforceId"].isin(top_predictions["ProviderSalesforceId"])].to_dict(orient="records")
        return types.SimpleNamespace(
            inference_run_id=predictions_df["InferenceRunId"].iloc[0],
            order_id=predictions_df["OrderSalesforceId"].iloc[0],
            top_k=self.shap_top_k,
            rows=payload_rows,
        )

    def dispatch_shap_async(self, payload, repository):
        self.dispatch_calls.append(payload)
        repository.write_shap_job([
            {
                "InferenceRunId": payload.inference_run_id,
                "OrderSalesforceId": payload.order_id,
                "ProviderSalesforceId": row["ProviderSalesforceId"],
                "FeatureName": "__job__",
                "ShapValue": 0.0,
            }
            for row in payload.rows
        ])


class ProviderDummyScorer(DummyScorer):
    def score(self, feature_df, missing_features_by_provider, feature_completeness_by_provider):
        rows = []
        scores = {"o1": 0.9, "o2": 0.4}
        for row in feature_df.itertuples(index=False):
            order_id = str(row.OrderSalesforceId)
            rows.append({
                "OrderSalesforceId": order_id,
                "ProviderSalesforceId": str(row.ProviderSalesforceId),
                "InferenceRunId": feature_df["InferenceRunId"].iloc[0],
                "PredictionScore": scores[order_id],
                "ProviderRank": 0,
                "ModelVersion": "opm_lgbm_classifier_v1_6_2",
                "FeatureVersion": "v1.6.2",
                "ExplanationStatus": "pending",
                "FeatureCompleteness": feature_completeness_by_provider[str(row.ProviderSalesforceId)],
                "MissingFeatures": missing_features_by_provider[str(row.ProviderSalesforceId)],
                "CreatedAtUtc": "2026-01-01T00:00:00+00:00",
            })
        result = pd.DataFrame(rows).sort_values(["PredictionScore", "OrderSalesforceId"], ascending=[False, True]).reset_index(drop=True)
        result["ProviderRank"] = range(1, len(result) + 1)
        return result


@pytest.fixture(autouse=True)
def reset_fallback_repo():
    DummyRepository.fallback_repo = None
    DummyRepository.force_from_settings = False


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def patch_flow(monkeypatch, repo, scorer):
    monkeypatch.setattr(main_module, "connect", lambda settings: repo)
    monkeypatch.setattr(main_module, "InferenceRepository", lambda connection, settings: repo)
    monkeypatch.setattr(main_module, "scorer", scorer)
    monkeypatch.setattr(main_module, "build_feature_audit_rows", lambda feature_df: feature_df.to_dict(orient="records"))
    monkeypatch.setattr(main_module, "write_feature_audit_rows", lambda connection, settings, rows: getattr(repo if repo.connection is connection else DummyRepository.fallback_repo, "feature_audit_rows_written").append(list(rows)))
    monkeypatch.setattr(main_module, "apply_specialty_filter", lambda eligible_df, order_df, provider_specialties_df, specialty_crosswalk_df, threshold: eligible_df.assign(specialty_match_tier=1.0))
    monkeypatch.setattr(main_module, "closing", lambda connection: nullcontext(connection))


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_endpoint_validates_model(monkeypatch, client):
    dummy_scorer = DummyScorer()
    repo = DummyRepository(None, main_module.settings)
    monkeypatch.setattr(main_module, "scorer", dummy_scorer)
    monkeypatch.setattr(main_module, "connect", lambda settings: repo)
    monkeypatch.setattr(main_module, "InferenceRepository", lambda connection, settings: repo)
    monkeypatch.setattr(main_module, "closing", lambda connection: nullcontext(connection))

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": "opm_lgbm_classifier_v1_3"}
    assert dummy_scorer.loaded is True


def test_ready_endpoint_allows_missing_specialty_crosswalk(monkeypatch, client):
    class CrosswalkMissingRepo(DummyRepository):
        def required_tables_exist(self):
            return True, []

    repo = CrosswalkMissingRepo(None, main_module.settings)
    monkeypatch.setattr(main_module, "scorer", DummyScorer())
    monkeypatch.setattr(main_module, "connect", lambda settings: repo)
    monkeypatch.setattr(main_module, "InferenceRepository", lambda connection, settings: repo)
    monkeypatch.setattr(main_module, "closing", lambda connection: nullcontext(connection))

    response = client.get("/ready")

    assert response.status_code == 200


def test_ready_endpoint_fails_when_required_tables_missing(monkeypatch, client):
    class MissingTablesRepo(DummyRepository):
        def validate_ready_tables(self):
            return {"source": [{"table": "dbo.Order", "reason": "missing"}], "mapping": [], "output": []}

    repo = MissingTablesRepo(None, main_module.settings)
    patch_flow(monkeypatch, repo, DummyScorer())

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"]["source"] == [{"table": "dbo.Order", "reason": "missing"}]


def test_recommendations_flow_persists_outputs(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"sql_write_enabled": True, "persist_shap": True, "mapping_mode": "sql"}))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 200
    body = response.json()
    assert body["OrderSalesforceId"] == "o1"
    assert body["CandidateCount"] == 2
    assert [item["ProviderSalesforceId"] for item in body["Recommendations"]] == ["p1", "p2"]
    assert [item["ProviderRank"] for item in body["Recommendations"]] == [1, 2]
    assert body["OutputPersistence"]["enabled"] is True
    assert body["OutputPersistence"]["stage1_status"] == "READY_TOP_N"
    assert body["OutputPersistence"]["stage1_prediction_rows"] == 2
    assert body["TimingSummary"]["output_persistence"] == "enabled"
    assert len(repo.inference_results_written) == 2
    assert repo.inference_results_written[0]["kwargs"]["shap_status"] == "PENDING"
    assert repo.inference_results_written[1]["kwargs"]["candidate_count"] == 2
    assert repo.inference_results_written[0]["predictions"]["ProviderRank"].tolist() == [1, 2]
    assert len(repo.timings_written[0]) > 0
    assert len(repo.filter_audits_written[0]) == 2
    assert len(repo.feature_audit_rows_written[0]) == 2


def test_provider_to_order_endpoint_ranks_orders_and_persists_direction(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, ProviderDummyScorer())
    monkeypatch.setattr(
        main_module,
        "settings",
        main_module.settings.model_copy(update={"sql_write_enabled": True, "persist_shap": False}),
    )

    response = client.post("/v1/providers/p1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 200
    body = response.json()
    assert body["ProviderSalesforceId"] == "p1"
    assert body["CandidateCount"] == 2
    assert [item["OrderSalesforceId"] for item in body["Recommendations"]] == ["o1", "o2"]
    assert [item["OrderRank"] for item in body["Recommendations"]] == [1, 2]
    assert repo.inference_results_written
    assert repo.inference_results_written[0]["kwargs"]["match_direction"] == "PROVIDER_TO_ORDER"


def test_provider_to_order_legacy_endpoint_remains_supported(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, ProviderDummyScorer())

    response = client.post("/v1/providers/p1/orders", json={"persist_outputs": False})

    assert response.status_code == 200
    assert response.json()["Recommendations"][0]["OrderRank"] == 1


def test_provider_to_order_endpoint_returns_404_for_unknown_provider(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, ProviderDummyScorer())

    response = client.post("/v1/providers/unknown/recommendations", json={"persist_outputs": False})

    assert response.status_code == 404
    assert response.json()["detail"] == "Provider not found: unknown"


def test_recommendations_flow_returns_empty_for_zero_candidates(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings, scenario="zero")
    patch_flow(monkeypatch, repo, DummyScorer())

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 200
    body = response.json()
    assert body["CandidateCount"] == 0
    assert body["Recommendations"] == []
    assert repo.predictions_written == []
    assert len(repo.timings_written[0]) > 0
    assert len(repo.filter_audits_written[0]) == 2


def test_failure_attempts_timing_and_filter_persistence(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    failure_calls = []
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"sql_write_enabled": True}))
    monkeypatch.setattr(main_module, "InferenceRepository", DummyRepository)
    def fail_write(*args, **kwargs):
        raise RuntimeError("consolidated persistence failure")
    repo.write_inference_results = fail_write
    monkeypatch.setattr(main_module, "_persist_failure_artifacts", lambda **kwargs: failure_calls.append(kwargs))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 500
    assert len(failure_calls) == 1
    assert failure_calls[0]["persist_outputs"] is True
    assert failure_calls[0]["predictions_df"] is not None
    assert len(failure_calls[0]["feature_audit_rows"]) == 2


def test_repeated_requests_get_distinct_run_ids(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, DummyScorer())

    first = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": False})
    second = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": False})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["InferenceRunId"] != second.json()["InferenceRunId"]


def test_recommendations_flow_skips_sql_writes_when_disabled(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"sql_write_enabled": False}))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 200
    body = response.json()
    assert body["OutputPersistence"] == {"enabled": False, "status": "disabled"}
    assert body["TimingSummary"]["output_persistence"] == "disabled"
    assert repo.predictions_written == []
    assert repo.timings_written == []
    assert repo.filter_audits_written == []
    assert repo.feature_audit_rows_written == []


def test_recommendations_exact_mapping_mode_skips_mapping_loads(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    load_calls = []
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"mapping_mode": "exact"}))
    monkeypatch.setattr(repo, "load_mapping_table", lambda table_name: load_calls.append(table_name) or pd.DataFrame(columns=["order_token", "clinician_token", "relation"]))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": False})

    assert response.status_code == 200
    assert load_calls == []


def test_recommendations_sql_mapping_mode_loads_mapping_tables(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    load_calls = []
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"mapping_mode": "sql"}))
    monkeypatch.setattr(repo, "load_mapping_table", lambda table_name: load_calls.append(table_name) or pd.DataFrame(columns=["order_token", "clinician_token", "relation"]))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": False})

    assert response.status_code == 200
    assert load_calls == [
        main_module.settings.assignment_mapping_table,
        main_module.settings.shift_mapping_table,
        main_module.settings.location_mapping_table,
    ]


def test_failure_skips_fallback_persistence_when_sql_writes_disabled(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    failure_calls = []
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"sql_write_enabled": False}))
    monkeypatch.setattr(main_module, "build_feature_matrix", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("feature build failed")))
    monkeypatch.setattr(main_module, "_persist_failure_artifacts", lambda **kwargs: failure_calls.append(kwargs))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 500
    assert len(failure_calls) == 1
    assert failure_calls[0]["persist_outputs"] is False


def test_shap_dispatch_is_async_and_top_k(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    scorer = DummyScorer(shap_enabled=True, shap_top_k=1)
    patch_flow(monkeypatch, repo, scorer)
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"sql_write_enabled": True, "persist_shap": True}))

    response = client.post("/v1/orders/o1/recommendations", json={"persist_outputs": True})

    assert response.status_code == 200
    assert len(scorer.dispatch_calls) == 1
    payload = scorer.dispatch_calls[0]
    assert payload.top_k == 1
    assert [row["ProviderSalesforceId"] for row in payload.rows] == ["p1"]
    assert response.json()["Recommendations"][0]["ProviderSalesforceId"] == "p1"
    assert len(repo.shap_jobs_written[0]) == 1


def test_ready_endpoint_skips_mapping_and_output_checks_in_smoke_mode(monkeypatch, client):
    repo = DummyRepository(None, main_module.settings)
    patch_flow(monkeypatch, repo, DummyScorer())
    monkeypatch.setattr(main_module, "settings", main_module.settings.model_copy(update={"mapping_mode": "exact", "require_output_tables": False}))

    captured = {}

    def validate_ready_tables():
        captured["mapping_mode"] = main_module.settings.mapping_mode
        captured["require_output_tables"] = main_module.settings.require_output_tables
        return {"source": [], "mapping": [], "output": []}

    monkeypatch.setattr(repo, "validate_ready_tables", validate_ready_tables)

    response = client.get("/ready")

    assert response.status_code == 200
    assert captured == {"mapping_mode": "exact", "require_output_tables": False}
