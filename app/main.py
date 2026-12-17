from __future__ import annotations

import logging
import inspect
import uuid
import time
import json
import math
import threading
from functools import wraps
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import MAPPING_MODES, get_settings
from app.db import connect
from app.eligibility import apply_order_provider_compatibility, apply_provider_eligibility, create_candidate_pairs, create_provider_order_pairs, normalize_order
from app.features import FEATURE_COLS, build_feature_matrix
from app.outputs import ProviderOrderRecommendationResponse, RecommendationResponse, build_empty_response, build_provider_response, build_response
from app.repository import InferenceRepository, build_feature_audit_rows, write_feature_audit_rows
from app.scoring import ModelScorer
from app.specialty import apply_provider_order_filters, apply_specialty_filter
from app.timing import TimingRecorder, build_timing_summary, timed_stage, utc_now_iso


class RecommendationRequest(BaseModel):
    persist_outputs: bool = True


settings = get_settings()
app = FastAPI(title=settings.app_name)
scorer = ModelScorer(settings)
logger = logging.getLogger(__name__)
# Keep interactive Stage 1 base writes independent from the potentially large
# Stage 2 workload.  Stage 2 is deliberately single-flight so it cannot create
# a second wave of concurrent SQL writes against InferenceResults.
_base_persistence_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="inference-base-persist",
)
_stage2_persistence_executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="inference-stage2-persist",
)
_stage2_persistence_semaphore = threading.Semaphore(1)
_interactive_condition = threading.Condition()
_active_interactive_requests = 0
_waiting_interactive_requests = 0
_enrichment_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inference-enrichment")


def _interactive_request(function):
    """Give interactive requests priority over background Stage 2 work."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        global _active_interactive_requests, _waiting_interactive_requests
        with _interactive_condition:
            _waiting_interactive_requests += 1
            _active_interactive_requests += 1
            _waiting_interactive_requests -= 1
        try:
            return function(*args, **kwargs)
        finally:
            with _interactive_condition:
                _active_interactive_requests -= 1
                _interactive_condition.notify_all()
    return wrapped


def _is_retryable_stage2_error(error: Exception) -> bool:
    text = str(error).lower()
    return any(token in text for token in (
        "deadlock",
        "lock request time out",
        "timeout expired",
        "08s01",
        "40001",
    ))


def _run_stage2_write(operation, *, description: str, attempts: int = 3):
    """Retry transient SQL contention without retrying permanent failures."""
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as error:
            if not _is_retryable_stage2_error(error) or attempt == attempts:
                raise
            delay = float(2 ** (attempt - 1))
            logger.warning(
                "Retrying Stage 2 write description=%s attempt=%s delay=%.1fs error=%s",
                description,
                attempt + 1,
                delay,
                error,
            )
            time.sleep(delay)


def _effective_persistence_enabled(request_persist_outputs: bool) -> bool:
    return bool(settings.sql_write_enabled and request_persist_outputs)


def _persist_base_rows(
    predictions_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    settings_snapshot,
    match_direction: str,
) -> None:
    """Persist pending base rows on an independent SQL connection."""
    repository = InferenceRepository.from_settings(settings_snapshot)
    try:
        repository.write_inference_results(
            predictions_df,
            feature_df,
            [],
            FEATURE_COLS,
            result_status="READY_TOP_N" if match_direction != "STAGE2" else "PROCESSING",
            shap_status="PENDING",
            match_direction=match_direction if match_direction != "STAGE2" else "ORDER_TO_PROVIDER",
            candidate_count=int(predictions_df["CandidateCount"].iloc[0]) if "CandidateCount" in predictions_df else len(predictions_df),
        )
    finally:
        repository.connection.close()


def _run_stage2_persistence(*args) -> None:
    """Run one Stage 2 job at a time, even if callers queue multiple jobs."""
    with _interactive_condition:
        while _active_interactive_requests or _waiting_interactive_requests:
            _interactive_condition.wait(timeout=1.0)
    with _stage2_persistence_semaphore:
        _persist_remaining_batches(*args)


def _schedule_base_persistence(repository, predictions_df, feature_df, settings_snapshot, match_direction):
    """Use an independent connection in production; keep test doubles synchronous."""
    if type(repository) is not InferenceRepository:
        repository.write_inference_results(
            predictions_df,
            feature_df,
            [],
            FEATURE_COLS,
            result_status="READY_TOP_N",
            shap_status="PENDING",
            match_direction=match_direction,
            candidate_count=int(predictions_df["CandidateCount"].iloc[0]),
        )
        return None, None
    started = time.perf_counter()
    return (
        _base_persistence_executor.submit(
            _persist_base_rows,
            predictions_df,
            feature_df,
            settings_snapshot,
            match_direction,
        ),
        started,
    )


def _shap_dispatch_enabled(request_persist_outputs: bool) -> bool:
    return bool(settings.persist_shap and _effective_persistence_enabled(request_persist_outputs))


def _rows_for_providers(rows: list[dict], provider_ids: set[str]) -> list[dict]:
    return [row for row in rows if str(row.get("ProviderSalesforceId")) in provider_ids]


def _rows_for_pairs(rows: list[dict], pairs: set[tuple[str, str]]) -> list[dict]:
    return [
        row for row in rows
        if (str(row.get("OrderSalesforceId")), str(row.get("ProviderSalesforceId"))) in pairs
    ]


_ENRICHMENT_FIELDS = {
    "miles_to_assignment": "distance_from_job_miles",
    "active_license_state_match": "active_license_state_match",
    "geo_preference_match": "geographic_preference_match",
    "board_certified": "board_certification_match",
    "presented_history": "present_history",
    "imlc_loq": "imlc_flag",
    "credentialing_status": "cred_status",
    "risk_decision": "risk_decision",
    "procedure_count_12m": "axuall_procedure_count_12m",
    "task_count_12m": "sf_task_count_12m",
    "backdoor_recent": "backdoor_recent",
}


def _json_safe(value):
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value) and not isinstance(value, (list, tuple, dict)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _build_additional_attributes(feature_df: pd.DataFrame, predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Build pair-keyed business attributes without issuing row-by-row SQL."""
    if feature_df.empty or predictions_df.empty:
        return pd.DataFrame(columns=["OrderSalesforceId", "ProviderSalesforceId", "AdditionalAttributesJson", "EnrichmentStatus"])
    keys = ["OrderSalesforceId", "ProviderSalesforceId"]
    source = feature_df.drop_duplicates(keys).set_index(keys)
    rows = []
    for prediction in predictions_df[keys].drop_duplicates().itertuples(index=False):
        key = (str(prediction.OrderSalesforceId), str(prediction.ProviderSalesforceId))
        if key not in source.index:
            continue
        source_row = source.loc[key]
        if isinstance(source_row, pd.DataFrame):
            source_row = source_row.iloc[0]
        attributes = {}
        for output_name, source_name in _ENRICHMENT_FIELDS.items():
            if source_name in source_row.index:
                attributes[output_name] = _json_safe(source_row[source_name])
        for output_name, source_name in {
            "order_name": "order_Name",
            "order_external_id": "order_ExternalId",
            "order_state": "order_ShippingState",
            "order_start_date": "order_StartDate",
            "order_end_date": "order_EndDate",
            "provider_title": "clin_Provider_Title__c",
            "provider_level": "clin_Provider_Level__c",
            "provider_state": "clin_MailingState",
        }.items():
            if source_name in source_row.index:
                attributes[output_name] = _json_safe(source_row[source_name])
        rows.append({
            "OrderSalesforceId": key[0],
            "ProviderSalesforceId": key[1],
            "AdditionalAttributesJson": json.dumps(attributes, allow_nan=False, default=str),
            "EnrichmentStatus": "COMPLETE",
        })
    return pd.DataFrame(rows)


def _persist_remaining_batches(
    predictions_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    feature_audit_rows: list[dict],
    settings_snapshot,
    total_candidate_count: int,
    match_direction: str = "ORDER_TO_PROVIDER",
) -> None:
    """Persist ranks after TOP_N in independent transactions.

    The worker opens its own SQL connection so the request connection can be
    closed and the HTTP response returned immediately after stage 1.  A durable
    queue can replace this executor later without changing the batch contract.
    """
    if predictions_df.empty:
        return
    repository = None
    started = time.perf_counter()
    prediction_write_seconds = 0.0
    shap_compute_seconds = 0.0
    shap_write_seconds = 0.0
    run_id = str(predictions_df["InferenceRunId"].iloc[0])
    order_id = str(predictions_df["OrderSalesforceId"].iloc[0])
    try:
        repository = InferenceRepository.from_settings(settings_snapshot)
        worker_scorer = ModelScorer(settings_snapshot) if settings_snapshot.persist_remaining_shap and settings_snapshot.shap_enabled else None
        batch_size = max(1, int(settings_snapshot.persistence_batch_size))
        for start in range(0, len(predictions_df), batch_size):
            batch = predictions_df.iloc[start:start + batch_size].copy()
            batch["ExplanationStatus"] = "COMPLETE"
            batch["CandidateCount"] = int(total_candidate_count)
            batch_keys = set(
                zip(
                    batch["OrderSalesforceId"].astype(str),
                    batch["ProviderSalesforceId"].astype(str),
                )
            )
            batch_features = feature_df.loc[
                feature_df[["OrderSalesforceId", "ProviderSalesforceId"]]
                .astype(str)
                .apply(tuple, axis=1)
                .isin(batch_keys)
            ].copy()
            _run_stage2_write(
                lambda: repository.write_inference_results(
                    batch,
                    batch_features,
                    [],
                    FEATURE_COLS,
                    result_status="COMPLETE",
                    shap_status="PENDING",
                    match_direction=match_direction,
                    candidate_count=total_candidate_count,
                ),
                description=f"base:{run_id}:{start}",
            )
            shap_rows = []
            if worker_scorer is not None:
                shap_started = time.perf_counter()
                payload = worker_scorer.build_shap_dispatch_payload(batch_features, batch, top_k=len(batch))
                shap_compute_seconds += time.perf_counter() - shap_started
                if payload is not None:
                    shap_rows = worker_scorer.dispatch_shap_async(payload, repository, persist=False)
            additional_attributes_df = _build_additional_attributes(batch_features, batch)
            batch_started = time.perf_counter()
            _run_stage2_write(
                lambda: repository.update_inference_result_payloads(
                    batch,
                    batch_features,
                    shap_rows,
                    additional_attributes_df,
                    FEATURE_COLS,
                    candidate_count=total_candidate_count,
                ),
                description=f"payload:{run_id}:{start}",
            )
            prediction_write_seconds += time.perf_counter() - batch_started
            if settings_snapshot.legacy_validation_writes:
                repository.write_predictions(batch)
                if shap_rows:
                    shap_write_started = time.perf_counter()
                    repository.write_shap_job(shap_rows)
                    shap_write_seconds += time.perf_counter() - shap_write_started
            if feature_audit_rows and settings_snapshot.feature_audit_table:
                ids = set(batch["ProviderSalesforceId"].astype(str))
                write_feature_audit_rows(repository.connection, settings_snapshot, _rows_for_providers(feature_audit_rows, ids))
        elapsed = time.perf_counter() - started
        repository.write_timings([{
            "InferenceRunId": run_id,
            "OrderSalesforceId": order_id,
            "Stage": "stage2_persistence",
            "StartedAtUtc": pd.Timestamp.utcnow().isoformat(),
            "ElapsedSeconds": elapsed,
            "RowCount": len(predictions_df),
            "Status": "COMPLETE",
            "Details": f"batches of {batch_size}; run COMPLETE",
        }])
        repository.write_timings([
            {
                "InferenceRunId": run_id,
                "OrderSalesforceId": order_id,
                "Stage": "stage2_prediction_persistence",
                "StartedAtUtc": pd.Timestamp.utcnow().isoformat(),
                "ElapsedSeconds": prediction_write_seconds,
                "RowCount": len(predictions_df),
                "Status": "COMPLETE",
                "Details": f"batches of {batch_size}",
            },
            {
                "InferenceRunId": run_id,
                "OrderSalesforceId": order_id,
                "Stage": "stage2_shap_computation",
                "StartedAtUtc": pd.Timestamp.utcnow().isoformat(),
                "ElapsedSeconds": shap_compute_seconds,
                "RowCount": len(predictions_df) if worker_scorer is not None else 0,
                "Status": "COMPLETE" if worker_scorer is not None else "SKIPPED",
                "Details": f"{len(predictions_df) * len(FEATURE_COLS)} SHAP rows" if worker_scorer is not None else "disabled",
            },
            {
                "InferenceRunId": run_id,
                "OrderSalesforceId": order_id,
                "Stage": "stage2_shap_persistence",
                "StartedAtUtc": pd.Timestamp.utcnow().isoformat(),
                "ElapsedSeconds": shap_write_seconds,
                "RowCount": len(predictions_df) * len(FEATURE_COLS) if worker_scorer is not None else 0,
                "Status": "COMPLETE" if worker_scorer is not None else "SKIPPED",
                "Details": f"batches of {batch_size}" if worker_scorer is not None else "disabled",
            },
        ])
        logger.info("Stage 2 persistence completed run=%s rows=%s elapsed=%.3f", run_id, len(predictions_df), elapsed)
    except Exception:
        logger.exception("Stage 2 persistence failed run=%s", run_id)
        if repository is not None:
            try:
                repository.write_timings([{
                    "InferenceRunId": run_id,
                    "OrderSalesforceId": order_id,
                    "Stage": "stage2_persistence",
                    "StartedAtUtc": pd.Timestamp.utcnow().isoformat(),
                    "ElapsedSeconds": time.perf_counter() - started,
                    "RowCount": 0,
                    "Status": "FAILED",
                    "Details": "remaining-row persistence failed; run PARTIAL",
                }])
            except Exception:
                logger.exception("Could not record stage 2 failure run=%s", run_id)
    finally:
        if repository is not None:
            repository.close()


def _empty_mapping_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["order_token", "clinician_token", "relation"])


def _persist_run_artifacts(
    repository: InferenceRepository,
    *,
    persist_outputs: bool,
    recorder: TimingRecorder,
    predictions_df: pd.DataFrame | None,
    feature_audit_rows: list[dict],
    shap_payload,
) -> None:
    if not persist_outputs:
        logger.info("Output persistence disabled; skipping SQL writes.")
        return
    if repository.settings.legacy_validation_writes and predictions_df is not None and not predictions_df.empty:
        repository.write_predictions(predictions_df)
    if feature_audit_rows:
        write_feature_audit_rows(repository.connection, repository.settings, feature_audit_rows)
    repository.write_filter_audits(recorder.filters_as_dicts())
    repository.write_timings(recorder.as_dicts())
    if repository.settings.legacy_validation_writes and shap_payload is not None:
        repository.write_shap_job([
            {
                "InferenceRunId": shap_payload.inference_run_id,
                "OrderSalesforceId": shap_payload.order_id,
                "ProviderSalesforceId": row["ProviderSalesforceId"],
                "FeatureName": "__job__",
                "ShapValue": 0.0,
            }
            for row in shap_payload.rows
        ])


def _persist_failure_artifacts(
    *,
    persist_outputs: bool,
    recorder: TimingRecorder,
    predictions_df: pd.DataFrame | None,
    feature_audit_rows: list[dict],
) -> None:
    if not persist_outputs:
        logger.info("Output persistence disabled; skipping failure-path SQL writes.")
        return
    repository = None
    try:
        repository = InferenceRepository.from_settings(settings)
        _persist_run_artifacts(
            repository,
            persist_outputs=True,
            recorder=recorder,
            predictions_df=predictions_df,
            feature_audit_rows=feature_audit_rows,
            shap_payload=None,
        )
    except Exception:
        return
    finally:
        if repository is not None:
            repository.close()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": settings.app_name}


@app.get("/ready")
def ready() -> dict:
    if settings.mapping_mode not in MAPPING_MODES:
        raise HTTPException(status_code=503, detail={"mapping_mode": settings.mapping_mode, "supported_mapping_modes": sorted(MAPPING_MODES)})
    model_version = scorer.validate_ready()
    with closing(connect(settings)) as connection:
        repository = InferenceRepository(connection, settings)
        readiness_failures = repository.validate_ready_tables()
    if any(readiness_failures.values()):
        raise HTTPException(status_code=503, detail=readiness_failures)
    return {"status": "ready", "model_version": model_version}


@app.post("/v1/orders/{order_id}/recommendations", response_model=RecommendationResponse)
@_interactive_request
def recommend(order_id: str, request: RecommendationRequest) -> RecommendationResponse:
    inference_run_id = f"opm_{order_id}_{uuid.uuid4().hex[:12]}"
    recorder = TimingRecorder(inference_run_id=inference_run_id, order_id=order_id)
    response: RecommendationResponse | None = None
    feature_df: pd.DataFrame | None = None
    predictions_df: pd.DataFrame | None = None
    feature_audit_rows: list[dict] = []
    shap_payload = None
    shap_rows = None
    shap_written_by_dispatch = False
    shap_persisted = False
    remaining_predictions_df: pd.DataFrame | None = None
    persistence_details: dict = {}
    persistence_enabled = _effective_persistence_enabled(request.persist_outputs)
    persistence_status = "enabled" if persistence_enabled else "disabled"

    try:
        with timed_stage(recorder, "total_request_time") as total_stage:
            with closing(connect(settings)) as connection:
                repository = InferenceRepository(connection, settings)

                with timed_stage(recorder, "order_load", details=settings.order_table) as stage:
                    order_df = repository.load_order(order_id)
                    stage["row_count"] = len(order_df)
                if order_df.empty:
                    raise HTTPException(status_code=404, detail=f"Order not found: {order_id}")
                order_df = normalize_order(order_df)

                with timed_stage(recorder, "clinician_load", details=settings.contact_table) as stage:
                    sql_filtered = hasattr(repository, "load_filtered_clinicians")
                    if sql_filtered:
                        clinicians_df = repository.load_filtered_clinicians(order_df, settings.specialty_match_threshold)
                    else:
                        clinicians_df = repository.load_clinicians()
                    stage["row_count"] = len(clinicians_df)

                with timed_stage(recorder, "eligibility_filtering") as stage:
                    if sql_filtered:
                        # load_filtered_clinicians applies the authoritative hard
                        # filters in SQL. Do not repeat them in Python.
                        eligible_df = clinicians_df.copy()
                        stage["details"] = "sql_authoritative"
                    else:
                        # Compatibility fallback for repositories that do not
                        # implement the optimized SQL loader.
                        eligible_df = apply_provider_eligibility(clinicians_df)
                        eligible_df = apply_order_provider_compatibility(order_df, eligible_df)
                        stage["details"] = "python_fallback"
                    stage["row_count"] = len(eligible_df)
                    recorder.record_filter("hard_filters_v1_6_2_specialty_tier_080", "combined_hard_filters", len(clinicians_df), len(eligible_df))

                if sql_filtered:
                    with timed_stage(recorder, "specialty_load", details="integrated_sql") as stage:
                        # Specialty rows and the crosswalk tier are already
                        # joined and aggregated by the SQL candidate query.
                        specialty_df = eligible_df.copy()
                        stage["row_count"] = len(specialty_df)
                    with timed_stage(recorder, "specialty_filtering", details="integrated_sql") as stage:
                        stage["row_count"] = len(specialty_df)
                        recorder.record_filter("hard_filters_v1_6_2_specialty_tier_080", "specialty_filter", len(eligible_df), len(specialty_df))
                else:
                    with timed_stage(recorder, "specialty_load") as stage:
                        provider_specialties_df = repository.load_provider_specialties(eligible_df["ProviderSalesforceId"].astype(str).tolist())
                        specialty_crosswalk_df = repository.load_specialty_crosswalk()
                        stage["row_count"] = len(provider_specialties_df)
                    with timed_stage(recorder, "specialty_filtering") as stage:
                        specialty_df = apply_specialty_filter(eligible_df, order_df, provider_specialties_df, specialty_crosswalk_df, settings.specialty_match_threshold)
                        stage["row_count"] = len(specialty_df)
                        recorder.record_filter("hard_filters_v1_6_2_specialty_tier_080", "specialty_filter", len(eligible_df), len(specialty_df))

                with timed_stage(recorder, "candidate_generation") as stage:
                    candidates_df = create_candidate_pairs(order_df, specialty_df)
                    if not candidates_df.empty:
                        candidates_df["InferenceRunId"] = inference_run_id
                    stage["row_count"] = len(candidates_df)

                if candidates_df.empty:
                    response = build_empty_response(
                        inference_run_id=inference_run_id,
                        order_id=order_id,
                        model_version=settings.model_version,
                        feature_completeness=settings.feature_completeness_mode,
                        timings=[],
                    )
                else:
                    provider_ids = specialty_df["ProviderSalesforceId"].astype(str).tolist()
                    npis = specialty_df.get("clin_NPI_Number__c", []).astype(str).tolist() if not specialty_df.empty else []
                    with timed_stage(recorder, "account_context_load") as stage:
                        bundle_loader = repository.load_historical_bundle
                        bundle_parameters = inspect.signature(bundle_loader).parameters
                        if "order_id" in bundle_parameters:
                            historical = bundle_loader(
                                provider_ids,
                                npis,
                                order_date=order_df["EntryDate"].iloc[0],
                                order_id=order_id,
                            )
                        elif "order_date" in bundle_parameters:
                            historical = bundle_loader(
                                provider_ids,
                                npis,
                                order_date=order_df["EntryDate"].iloc[0],
                            )
                        else:
                            # Compatibility with lightweight repository doubles
                            # and older adapters that do not accept the cutoff.
                            historical = bundle_loader(provider_ids, npis)
                        stage["row_count"] = len(provider_ids)
                        for source_name, elapsed_seconds in historical.source_timings.items():
                            recorder.record(
                                f"history_{source_name}",
                                utc_now_iso(),
                                elapsed_seconds,
                                row_count=historical.source_row_counts.get(source_name),
                                details="historical_source",
                            )

                    with timed_stage(recorder, "feature_preparation") as stage:
                        if settings.mapping_mode == "sql":
                            assignment_mapping_df = repository.load_mapping_table(settings.assignment_mapping_table)
                            shift_mapping_df = repository.load_mapping_table(settings.shift_mapping_table)
                            location_mapping_df = repository.load_mapping_table(settings.location_mapping_table)
                        else:
                            assignment_mapping_df = _empty_mapping_df()
                            shift_mapping_df = _empty_mapping_df()
                            location_mapping_df = _empty_mapping_df()
                            stage["details"] = "exact"
                        feature_result = build_feature_matrix(candidates_df, historical, assignment_mapping_df, shift_mapping_df, location_mapping_df, settings)
                        feature_df = feature_result.feature_df.copy()
                        feature_df["InferenceRunId"] = inference_run_id
                        feature_audit_rows = build_feature_audit_rows(feature_df)
                        stage["row_count"] = len(feature_df)

                    with timed_stage(recorder, "model_inference") as stage:
                        predictions_df = scorer.score(
                            feature_df,
                            feature_result.missing_features_by_provider,
                            feature_result.feature_completeness_by_provider,
                        )
                        stage["row_count"] = len(predictions_df)

                    with timed_stage(recorder, "shap_computation", details="native TreeSHAP") as stage:
                        base_future = None
                        base_started = None
                        if persistence_enabled and predictions_df is not None and not predictions_df.empty:
                            base_top_n = min(max(1, int(settings.top_n_persist)), len(predictions_df))
                            base_top_predictions = predictions_df.head(base_top_n).copy()
                            base_top_predictions["ExplanationStatus"] = "READY_TOP_N"
                            base_top_predictions["CandidateCount"] = len(predictions_df)
                            base_future, base_started = _schedule_base_persistence(
                                repository,
                                base_top_predictions,
                                feature_df,
                                settings,
                                "ORDER_TO_PROVIDER",
                            )
                        enrichment_future = None
                        enrichment_started = None
                        if persistence_enabled and predictions_df is not None and not predictions_df.empty:
                            enrich_top_n = min(max(1, int(settings.top_n_persist)), len(predictions_df))
                            enrichment_started = time.perf_counter()
                            enrichment_future = _enrichment_executor.submit(
                                _build_additional_attributes,
                                feature_df,
                                predictions_df.head(enrich_top_n),
                            )
                        if settings.shap_enabled:
                            shap_payload = scorer.build_shap_dispatch_payload(feature_df, predictions_df)
                            stage["row_count"] = 0 if shap_payload is None else len(shap_payload.rows)
                            stage["status"] = "COMPUTED" if shap_payload is not None else "SKIPPED"
                        else:
                            stage["row_count"] = 0
                            stage["status"] = "SKIPPED"
                            stage["details"] = "disabled"

                    with timed_stage(recorder, "shap_row_preparation", details="native TreeSHAP rows") as stage:
                        if shap_payload is not None and _shap_dispatch_enabled(request.persist_outputs):
                            dispatch = scorer.dispatch_shap_async
                            if "persist" in inspect.signature(dispatch).parameters:
                                shap_rows = dispatch(shap_payload, repository, persist=False)
                            else:
                                dispatch(shap_payload, repository)
                                shap_rows = []
                                shap_written_by_dispatch = True
                            stage["row_count"] = len(shap_rows)
                            stage["status"] = "SUCCESS"
                        else:
                            stage["row_count"] = 0
                            stage["status"] = "SKIPPED"
                            stage["details"] = "disabled" if not settings.shap_enabled else "persistence_disabled"

                    with timed_stage(recorder, "shap_persistence", details=settings.shap_table or "disabled") as stage:
                        if shap_rows and not shap_written_by_dispatch and settings.legacy_validation_writes:
                            repository.write_shap_job(shap_rows)
                            shap_persisted = True
                            stage["row_count"] = len(shap_rows)
                            stage["status"] = "SUCCESS"
                        elif shap_written_by_dispatch and settings.legacy_validation_writes:
                            shap_persisted = True
                            stage["row_count"] = len(shap_payload.rows) * len(FEATURE_COLS)
                            stage["status"] = "SUCCESS"
                        else:
                            stage["row_count"] = 0
                            stage["status"] = "SKIPPED"
                            stage["details"] = "legacy_validation_disabled" if settings.shap_enabled else "disabled"

                    # A persisted request returns only the immediately
                    # available top-N rows. Building response objects for all
                    # candidates here was expensive and was not visible as a
                    # separate timing stage. Defer top-N construction to the
                    # persistence branch below; only non-persisted requests
                    # need the full candidate response.
                    if not persistence_enabled:
                        with timed_stage(
                            recorder,
                            "response_build_all_candidates",
                            details="full candidate response",
                        ) as stage:
                            response = build_response(
                                predictions_df,
                                [],
                                feature_df=feature_df,
                                shap_rows=shap_rows,
                            )
                            stage["row_count"] = len(predictions_df)

                with timed_stage(recorder, "output_persistence", details=settings.inference_results_table if persistence_enabled else "disabled") as stage:
                    if persistence_enabled:
                        if predictions_df is None or predictions_df.empty:
                            stage["row_count"] = 0
                            stage["status"] = "SUCCESS"
                            stage["details"] = "NO_CANDIDATES"
                            persistence_details = {
                                "enabled": True,
                                "status": "COMPLETE",
                                "stage1_status": "NO_CANDIDATES",
                                "stage1_prediction_rows": 0,
                                "stage1_shap_rows": 0,
                                "remaining_prediction_rows": 0,
                                "stage2_status": "COMPLETE",
                            }
                            remaining_predictions_df = pd.DataFrame()
                            repository.write_filter_audits(recorder.filters_as_dicts())
                        else:
                            top_n = min(max(1, int(settings.top_n_persist)), len(predictions_df))
                            top_predictions = predictions_df.head(top_n).copy()
                            remaining_predictions_df = predictions_df.iloc[top_n:].copy()
                            top_predictions["ExplanationStatus"] = "READY_TOP_N"
                            top_predictions["CandidateCount"] = len(predictions_df)
                            top_provider_ids = set(top_predictions["ProviderSalesforceId"].astype(str))
                            top_shap_rows = _rows_for_providers(shap_rows or [], top_provider_ids)
                            additional_attributes_df = (
                                enrichment_future.result()
                                if enrichment_future is not None
                                else _build_additional_attributes(feature_df, top_predictions)
                            )
                            if enrichment_started is not None:
                                recorder.record(
                                    "additional_attribute_enrichment",
                                    utc_now_iso(),
                                    time.perf_counter() - enrichment_started,
                                    row_count=len(additional_attributes_df),
                                    details="batch_enrichment_parallel_with_shap",
                                )
                            with timed_stage(
                                recorder,
                                "inference_results_persistence",
                                details=settings.inference_results_table,
                            ) as result_stage:
                                if base_future is not None:
                                    base_future.result()
                                    recorder.record(
                                        "inference_results_base_persistence",
                                        utc_now_iso(),
                                        time.perf_counter() - base_started,
                                        row_count=len(top_predictions),
                                        details="parallel_with_shap_and_enrichment",
                                    )
                                repository.update_inference_result_payloads(
                                    top_predictions,
                                    feature_df,
                                    top_shap_rows,
                                    additional_attributes_df,
                                    FEATURE_COLS,
                                    candidate_count=len(predictions_df),
                                )
                                result_stage["row_count"] = len(top_predictions)
                                result_stage["status"] = "SUCCESS"
                            if settings.legacy_validation_writes:
                                repository.write_predictions(top_predictions)
                            write_feature_audit_rows(
                                repository.connection,
                                repository.settings,
                                _rows_for_providers(feature_audit_rows, top_provider_ids),
                            )
                            repository.write_filter_audits(recorder.filters_as_dicts())
                            stage["row_count"] = len(top_predictions)
                            stage["details"] = f"stage1 READY_TOP_N; remaining={len(remaining_predictions_df)}"
                            persistence_details = {
                                "enabled": True,
                                "status": "PARTIAL",
                                "stage1_status": "READY_TOP_N",
                                "stage1_prediction_rows": len(top_predictions),
                                "stage1_shap_rows": len(top_shap_rows),
                                "remaining_prediction_rows": len(remaining_predictions_df),
                                "stage2_status": "QUEUED" if len(remaining_predictions_df) else "COMPLETE",
                            }
                            # Return the immediately available top-N rows. The
                            # remaining rows are persisted on a separate connection.
                            with timed_stage(
                                recorder,
                                "response_build_top_n",
                                details="top-N consumer response",
                            ) as response_stage:
                                response = build_response(
                                    top_predictions,
                                    [],
                                    feature_df=feature_df,
                                    shap_rows=top_shap_rows,
                                    shap_status="COMPUTED" if top_shap_rows else "PENDING",
                                )
                                response_stage["row_count"] = len(top_predictions)
                            if not remaining_predictions_df.empty:
                                if settings.async_remaining_persistence:
                                    _stage2_persistence_executor.submit(_run_stage2_persistence, remaining_predictions_df, feature_df, feature_audit_rows, settings, len(predictions_df))
                                else:
                                    _persist_remaining_batches(remaining_predictions_df, feature_df, feature_audit_rows, settings, len(predictions_df))
                    else:
                        stage["row_count"] = response.CandidateCount
                        stage["status"] = "SKIPPED"
                        logger.info("Output persistence disabled for run %s order %s.", inference_run_id, order_id)

            total_stage["row_count"] = response.CandidateCount
            # The total_request_time row is finalized when this context exits;
            # the complete timing set is persisted immediately below.
        if persistence_enabled:
            with closing(connect(settings)) as timing_connection:
                timing_repository = InferenceRepository(timing_connection, settings)
                timing_repository.write_timings(recorder.as_dicts())
    except Exception as error:
        recorder.mark_failure(error)
        _persist_failure_artifacts(
            persist_outputs=persistence_enabled,
            recorder=recorder,
            predictions_df=predictions_df,
            feature_audit_rows=feature_audit_rows,
        )
        raise
    finally:
        if response is not None:
            response.Timings = recorder.as_dicts()
            response.OutputPersistence = persistence_details or {"enabled": persistence_enabled, "status": persistence_status}
            response.TimingSummary = build_timing_summary(response.Timings, persistence_status)

    if response is None:
        raise HTTPException(status_code=500, detail="Recommendation flow did not produce a response.")

    logger.info(
        "Inference completed run_id=%s order_id=%s mapping_mode=%s persistence=%s candidate_count=%s prediction_count=%s total_time=%.6f",
        response.InferenceRunId,
        response.OrderSalesforceId,
        settings.mapping_mode,
        persistence_status,
        response.CandidateCount,
        len(response.Recommendations),
        float(response.TimingSummary.get("total_elapsed_seconds", 0.0)),
    )
    return response


@app.post(
    "/v1/providers/{provider_id}/recommendations",
    response_model=ProviderOrderRecommendationResponse,
    summary="Get ranked order recommendations for a provider",
)
@app.post(
    "/v1/providers/{provider_id}/orders",
    response_model=ProviderOrderRecommendationResponse,
    deprecated=True,
    summary="Legacy provider-to-order recommendations endpoint",
)
@_interactive_request
def recommend_orders_for_provider(
    provider_id: str,
    request: RecommendationRequest,
) -> ProviderOrderRecommendationResponse:
    """Rank eligible orders for one clinician using the shared OPM pipeline."""
    inference_run_id = f"opm_provider_{provider_id}_{uuid.uuid4().hex[:12]}"
    # InferenceTiming currently has an OrderSalesforceId column.  Preserve the
    # existing schema while making provider-run timings unambiguous.
    recorder = TimingRecorder(inference_run_id=inference_run_id, order_id=f"provider:{provider_id}")
    persistence_enabled = _effective_persistence_enabled(request.persist_outputs)
    response = None

    with timed_stage(recorder, "total_request_time") as total_stage:
        with closing(connect(settings)) as connection:
            repository = InferenceRepository(connection, settings)
            with timed_stage(recorder, "provider_load", details=settings.contact_table) as stage:
                provider_df = repository.load_clinician(provider_id)
                if provider_df.empty:
                    raise HTTPException(status_code=404, detail=f"Provider not found: {provider_id}")
                provider_df = apply_provider_eligibility(provider_df)
                if provider_df.empty:
                    raise HTTPException(status_code=404, detail=f"Provider is not eligible: {provider_id}")
                stage["row_count"] = len(provider_df)

            with timed_stage(recorder, "order_load", details=settings.order_table) as stage:
                order_pool = repository.load_provider_orders(provider_df)
                stage["row_count"] = len(order_pool)

            provider_specialties = repository.load_provider_specialties([str(provider_id)])
            crosswalk = repository.load_specialty_crosswalk()
            with timed_stage(recorder, "provider_order_filtering", details="specialty_level_title_contact") as stage:
                orders = apply_provider_order_filters(
                    provider_df,
                    order_pool,
                    provider_specialties,
                    crosswalk,
                    settings.specialty_match_threshold,
                )
                stage["row_count"] = len(orders)

            if orders.empty:
                raise HTTPException(status_code=404, detail=f"No eligible orders found for provider: {provider_id}")

            with timed_stage(recorder, "candidate_generation") as stage:
                candidates_df = create_provider_order_pairs(provider_df, orders)
                candidates_df["InferenceRunId"] = inference_run_id
                stage["row_count"] = len(candidates_df)

            provider_npi = str(provider_df.iloc[0].get("clin_NPI_Number__c") or "")
            with timed_stage(recorder, "account_context_load") as stage:
                historical = repository.load_provider_order_history(
                    provider_id,
                    candidates_df["OrderSalesforceId"].astype(str).tolist(),
                    candidates_df["EntryDate"].tolist(),
                    npi=provider_npi,
                )
                stage["row_count"] = len(candidates_df)
                for source_name, elapsed_seconds in historical.source_timings.items():
                    recorder.record(
                        f"history_{source_name}",
                        utc_now_iso(),
                        elapsed_seconds,
                        row_count=historical.source_row_counts.get(source_name),
                        details="historical_source",
                    )

            with timed_stage(recorder, "feature_preparation") as stage:
                if settings.mapping_mode == "sql":
                    assignment_mapping_df = repository.load_mapping_table(settings.assignment_mapping_table)
                    shift_mapping_df = repository.load_mapping_table(settings.shift_mapping_table)
                    location_mapping_df = repository.load_mapping_table(settings.location_mapping_table)
                else:
                    assignment_mapping_df = _empty_mapping_df()
                    shift_mapping_df = _empty_mapping_df()
                    location_mapping_df = _empty_mapping_df()
                feature_result = build_feature_matrix(
                    candidates_df,
                    historical,
                    assignment_mapping_df,
                    shift_mapping_df,
                    location_mapping_df,
                    settings,
                )
                feature_df = feature_result.feature_df.copy()
                feature_df["InferenceRunId"] = inference_run_id
                stage["row_count"] = len(feature_df)

            with timed_stage(recorder, "model_inference") as stage:
                predictions_df = scorer.score(
                    feature_df,
                    feature_result.missing_features_by_provider,
                    feature_result.feature_completeness_by_provider,
                )
                # The scorer ranks by score; for this route the rows represent
                # orders for the selected provider.
                predictions_df = predictions_df.sort_values(
                    ["PredictionScore", "OrderSalesforceId"],
                    ascending=[False, True],
                ).reset_index(drop=True)
                predictions_df["ProviderRank"] = range(1, len(predictions_df) + 1)
                stage["row_count"] = len(predictions_df)

            with timed_stage(recorder, "shap_computation", details="native TreeSHAP") as stage:
                shap_payload = scorer.build_shap_dispatch_payload(feature_df, predictions_df)
                stage["row_count"] = 0 if shap_payload is None else len(shap_payload.rows)
                stage["status"] = "COMPUTED" if shap_payload is not None else "SKIPPED"

            top_n = min(max(1, int(settings.top_n_persist)), len(predictions_df))
            top_predictions = predictions_df.head(top_n).copy()
            top_predictions["ExplanationStatus"] = "READY_TOP_N"
            top_predictions["CandidateCount"] = len(predictions_df)
            base_future = None
            base_started = None
            if persistence_enabled:
                base_future, base_started = _schedule_base_persistence(
                    repository,
                    top_predictions,
                    feature_df,
                    settings,
                    "PROVIDER_TO_ORDER",
                )
            enrichment_started = time.perf_counter()
            shap_future = (
                _enrichment_executor.submit(scorer.dispatch_shap_async, shap_payload, repository, False)
                if shap_payload is not None else None
            )
            enrichment_future = _enrichment_executor.submit(
                _build_additional_attributes, feature_df, top_predictions
            )
            shap_rows = shap_future.result() if shap_future is not None else []
            additional_attributes_df = enrichment_future.result()
            recorder.record(
                "additional_attribute_enrichment",
                utc_now_iso(),
                time.perf_counter() - enrichment_started,
                row_count=len(additional_attributes_df),
                details="batch_enrichment_parallel_with_shap",
            )
            top_pairs = {
                (str(row.OrderSalesforceId), str(row.ProviderSalesforceId))
                for row in top_predictions.itertuples(index=False)
            }
            top_shap_rows = _rows_for_pairs(shap_rows, top_pairs)

            with timed_stage(recorder, "inference_results_persistence", details=settings.inference_results_table) as stage:
                if persistence_enabled:
                    if base_future is not None:
                        base_future.result()
                        recorder.record(
                            "inference_results_base_persistence",
                            utc_now_iso(),
                            time.perf_counter() - base_started,
                            row_count=len(top_predictions),
                            details="parallel_with_shap_and_enrichment",
                        )
                    repository.update_inference_result_payloads(
                        top_predictions,
                        feature_df,
                        top_shap_rows,
                        additional_attributes_df,
                        FEATURE_COLS,
                        candidate_count=len(predictions_df),
                    )
                    stage["status"] = "SUCCESS"
                    stage["row_count"] = len(top_predictions)
                else:
                    stage["status"] = "SKIPPED"
                    stage["row_count"] = 0

            remaining = predictions_df.iloc[top_n:].copy()
            persistence_details = {
                "enabled": persistence_enabled,
                "status": "PARTIAL" if not remaining.empty else "COMPLETE",
                "stage1_status": "READY_TOP_N",
                "stage1_prediction_rows": len(top_predictions),
                "stage1_shap_rows": len(top_shap_rows),
                "remaining_prediction_rows": len(remaining),
                "stage2_status": "QUEUED" if not remaining.empty else "COMPLETE",
            }
            with timed_stage(recorder, "response_build_top_n", details="top-N consumer response") as stage:
                response = build_provider_response(
                    top_predictions,
                    [],
                    feature_df=feature_df,
                    shap_rows=top_shap_rows,
                    output_persistence=persistence_details,
                    candidate_count=len(predictions_df),
                )
                stage["row_count"] = len(top_predictions)
            if persistence_enabled and not remaining.empty and settings.async_remaining_persistence:
                _stage2_persistence_executor.submit(
                    _run_stage2_persistence,
                    remaining,
                    feature_df,
                    [],
                    settings,
                    len(predictions_df),
                    "PROVIDER_TO_ORDER",
                )
        total_stage["row_count"] = len(response.Recommendations) if response else 0

    if persistence_enabled:
        with closing(connect(settings)) as timing_connection:
            InferenceRepository(timing_connection, settings).write_timings(recorder.as_dicts())
    if response is None:
        raise HTTPException(status_code=500, detail="Provider recommendation flow did not produce a response.")
    response.Timings = recorder.as_dicts()
    response.TimingSummary = build_timing_summary(response.Timings, "enabled" if persistence_enabled else "disabled")
    logger.info(
        "Provider inference completed run_id=%s provider_id=%s candidates=%s total_time=%.3f",
        response.InferenceRunId,
        provider_id,
        response.CandidateCount,
        float(response.TimingSummary.get("total_elapsed_seconds", 0.0)),
    )
    return response
