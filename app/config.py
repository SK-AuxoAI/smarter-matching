from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


MAPPING_MODES = {"sql", "exact"}


class Settings(BaseSettings):
    app_name: str = "opm-v1-6-2-inference"
    app_port: int = 8000
    environment: str = "dev"

    sql_server: str = Field(default="", alias="SQL_SERVER")
    sql_database: str = Field(default="", alias="SQL_DATABASE")
    sql_driver: str = Field(default="ODBC Driver 18 for SQL Server", alias="SQL_DRIVER")
    sql_connection_timeout_seconds: int = Field(default=15, alias="SQL_CONNECTION_TIMEOUT_SECONDS")
    sql_query_timeout_seconds: int = Field(default=120, alias="SQL_QUERY_TIMEOUT_SECONDS")
    sql_encrypt: str = Field(default="yes", alias="SQL_ENCRYPT")
    sql_trust_server_certificate: str = Field(default="no", alias="SQL_TRUST_SERVER_CERTIFICATE")

    account_table: str = Field(default="dbo.Account", alias="ACCOUNT_TABLE")
    order_table: str = Field(default="dbo.[Order]", alias="ORDER_TABLE")
    contact_table: str = Field(default="dbo.Clinician", alias="CLINICIAN_TABLE")
    provider_specialty_table: str = Field(default="dbo.ProviderSpecialty", alias="PROVIDER_SPECIALTY_TABLE")
    specialty_crosswalk_table: str = Field(default="order_provider_match.opm_specialty_crosswalk", alias="SPECIALTY_CROSSWALK_TABLE")
    assignment_mapping_table: str = Field(default="order_provider_match.opm_assignment_type_token_mapping", alias="ASSIGNMENT_MAPPING_TABLE")
    shift_mapping_table: str = Field(default="order_provider_match.opm_shift_type_token_mapping", alias="SHIFT_MAPPING_TABLE")
    location_mapping_table: str = Field(default="order_provider_match.opm_location_type_token_mapping", alias="LOCATION_MAPPING_TABLE")
    licenses_table: str = Field(default="axuall.clinician_state_licenses", alias="LICENSES_TABLE")
    training_table: str = Field(default="axuall.clinician_training", alias="TRAINING_TABLE")
    procedures_table: str = Field(default="axuall.clinician_procedures", alias="PROCEDURES_TABLE")
    diagnosis_table: str = Field(default="axuall.clinician_diagnoses", alias="DIAGNOSIS_TABLE")
    tasks_table: str = Field(default="dbo.BackdoorNotes", alias="BACKDOOR_NOTES_TABLE")
    sf_tasks_table: str = Field(default="dbo.Task", alias="SF_TASKS_TABLE")
    risk_review_table: str = Field(default="dbo.RiskReview", alias="RISK_REVIEW_TABLE")
    credentialing_table: str = Field(default="dbo.Credentialing", alias="CREDENTIALING_TABLE")
    presents_table: str = Field(default="dbo.Present", alias="PRESENT_TABLE")
    job_response_table: str = Field(default="dbo.JobResponse", alias="JOB_RESPONSE_TABLE")
    predictions_table: str = Field(default="scoring.InferencePredictions", alias="PREDICTIONS_TABLE")
    inference_results_table: str = Field(default="scoring.InferenceResults", alias="INFERENCE_RESULTS_TABLE")
    timing_table: str = Field(default="scoring.InferenceTiming", alias="TIMING_TABLE")
    filter_audit_table: str = Field(default="", alias="FILTER_AUDIT_TABLE")
    feature_audit_table: str = Field(default="", alias="FEATURE_AUDIT_TABLE")
    shap_table: str = Field(default="scoring.InferenceShapValues", alias="SHAP_TABLE")
    shap_enabled: bool = Field(default=True, alias="SHAP_ENABLED")
    shap_top_k: int = Field(default=200, alias="SHAP_TOP_K")
    sql_write_enabled: bool = Field(default=True, alias="SQL_WRITE_ENABLED")
    require_output_tables: bool = Field(default=True, alias="REQUIRE_OUTPUT_TABLES")
    persist_shap: bool = Field(default=False, alias="PERSIST_SHAP")
    top_n_persist: int = Field(default=200, alias="TOP_N_PERSIST")
    # Keep Stage 2 transactions bounded so they release SQL locks promptly.
    # Deployments can override this (recommended range: 1000-2000).
    persistence_batch_size: int = Field(default=2000, alias="PERSISTENCE_BATCH_SIZE")
    persist_remaining_shap: bool = Field(default=True, alias="PERSIST_REMAINING_SHAP")
    async_remaining_persistence: bool = Field(default=True, alias="ASYNC_REMAINING_PERSISTENCE")
    # Legacy prediction/SHAP tables are opt-in for temporary UAT comparison.
    # Normal inference writes only to InferenceResults and InferenceTiming.
    legacy_validation_writes: bool = Field(default=False, alias="LEGACY_VALIDATION_WRITES")
    historical_query_workers: int = Field(default=6, alias="HISTORICAL_QUERY_WORKERS")
    mapping_cache_ttl_seconds: int = Field(default=300, alias="MAPPING_CACHE_TTL_SECONDS")
    provider_snapshot_table: str = Field(default="", alias="PROVIDER_SNAPSHOT_TABLE")
    provider_snapshot_cache_ttl_seconds: int = Field(default=300, alias="PROVIDER_SNAPSHOT_CACHE_TTL_SECONDS")
    use_provider_snapshot: bool = Field(default=False, alias="USE_PROVIDER_SNAPSHOT")
    mapping_mode: str = Field(default="sql", alias="MAPPING_MODE")

    model_version: str = Field(default="opm_lgbm_classifier_v1_6_2", alias="MODEL_VERSION")
    feature_completeness_mode: str = Field(default="azure_sql_partial", alias="FEATURE_COMPLETENESS_MODE")
    specialty_match_threshold: float = Field(default=0.80, alias="SPECIALTY_MATCH_THRESHOLD")
    lookback_months: int = Field(default=24, alias="LOOKBACK_MONTHS")
    job_response_inclusive: bool = Field(default=True, alias="JOB_RESPONSE_INCLUSIVE")

    model_path: Path = Field(default=MODEL_DIR / "opm_lgbm_classifier_v1_6_2.pkl", alias="MODEL_PATH")
    feature_contract_path: Path = Field(default=MODEL_DIR / "feature_contract_v1_6.json", alias="FEATURE_CONTRACT_PATH")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", populate_by_name=True, extra="ignore")

    @property
    def source_tables(self) -> list[str]:
        return [
            self.account_table,
            self.order_table,
            self.contact_table,
            self.provider_specialty_table,
            self.licenses_table,
            self.training_table,
            self.procedures_table,
            self.diagnosis_table,
            self.tasks_table,
            self.sf_tasks_table,
            self.risk_review_table,
            self.credentialing_table,
            self.presents_table,
            self.job_response_table,
        ]

    @property
    def optional_source_tables(self) -> list[str]:
        return [
            self.licenses_table,
            self.training_table,
            self.procedures_table,
            self.diagnosis_table,
            self.tasks_table,
            self.sf_tasks_table,
            self.risk_review_table,
            self.credentialing_table,
        ]

    @property
    def mapping_tables(self) -> list[str]:
        return [
            self.assignment_mapping_table,
            self.shift_mapping_table,
            self.location_mapping_table,
        ]

    @property
    def output_tables(self) -> list[str]:
        tables = [self.inference_results_table, self.timing_table]
        if self.legacy_validation_writes:
            tables.append(self.predictions_table)
        if self.filter_audit_table:
            tables.append(self.filter_audit_table)
        if self.feature_audit_table:
            tables.append(self.feature_audit_table)
        if self.legacy_validation_writes and self.shap_enabled and self.shap_table:
            tables.append(self.shap_table)
        return tables


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
