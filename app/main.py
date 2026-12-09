from __future__ import annotations

import logging
import inspect
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import MAPPING_MODES, get_settings
from app.db import connect
from app.eligibility import apply_order_provider_compatibility, apply_provider_eligibility, create_candidate_pairs, normalize_order
from app.features import FEATURE_COLS, build_feature_matrix
from app.outputs import RecommendationResponse, build_empty_response, build_response
from app.repository import InferenceRepository, build_feature_audit_rows, write_feature_audit_rows
from app.scoring import ModelScorer
from app.specialty import apply_specialty_filter
from app.timing import TimingRecorder, build_timing_summary, timed_stage, utc_now_iso


class RecommendationRequest(BaseModel):
    persist_outputs: bool = True


settings = get_settings()
app = FastAPI(title=settings.app_name)
scorer = ModelScorer(settings)
logger = logging.getLogger(__name__)
_persistence_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="inference-persist")


def _effective_persistence_enabled(request_persist_outputs: bool) -> bool:
    return bool(settings.sql_write_enabled and request_persist_outputs)


def _shap_dispatch_enabled(request_persist_outputs: bool) -> bool:
    return bool(settings.persist_shap and _effective_persistence_enabled(request_persist_outputs))


def _rows_for_providers(rows: list[dict], provider_ids: set[str]) -> list[dict]:
    return [row for row in rows if str(row.get("ProviderSalesforceId")) in provider_ids]


def _persist_remaining_batches(
    predictions_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    feature_audit_rows: list[dict],
    settings_snapshot,
    total_candidate_count: int,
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
            batch_started = time.perf_counter()
            repository.write_predictions(batch)
            prediction_write_seconds += time.perf_counter() - batch_started
            if worker_scorer is not None:
                provider_ids = set(batch["ProviderSalesforceId"].astype(str))
                batch_features = feature_df[feature_df["ProviderSalesforceId"].astype(str).isin(provider_ids)].copy()
                shap_started = time.perf_counter()
                payload = worker_scorer.build_shap_dispatch_payload(batch_features, batch, top_k=len(batch))
                shap_compute_seconds += time.perf_counter() - shap_started
                if payload is not None:
                    shap_rows = worker_scorer.dispatch_shap_async(payload, repository, persist=False)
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
    if predictions_df is not None and not predictions_df.empty:
        repository.write_predictions(predictions_df)
    if feature_audit_rows:
        write_feature_audit_rows(repository.connection, repository.settings, feature_audit_rows)
    repository.write_filter_audits(recorder.filters_as_dicts())
    repository.write_timings(recorder.as_dicts())
    if shap_payload is not None:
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
                        if shap_rows and not shap_written_by_dispatch:
                            repository.write_shap_job(shap_rows)
                            shap_persisted = True
                            stage["row_count"] = len(shap_rows)
                            stage["status"] = "SUCCESS"
                        elif shap_written_by_dispatch:
                            shap_persisted = True
                            stage["row_count"] = len(shap_payload.rows) * len(FEATURE_COLS)
                            stage["status"] = "SUCCESS"
                        else:
                            stage["row_count"] = 0
                            stage["status"] = "SKIPPED"
                            stage["details"] = "disabled" if not settings.shap_enabled else "persistence_disabled"

                    response = build_response(predictions_df, [])

                with timed_stage(recorder, "output_persistence", details=settings.predictions_table if persistence_enabled else "disabled") as stage:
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
                            repository.write_timings(recorder.as_dicts())
                        else:
                            top_n = min(max(1, int(settings.top_n_persist)), len(predictions_df))
                            top_predictions = predictions_df.head(top_n).copy()
                            remaining_predictions_df = predictions_df.iloc[top_n:].copy()
                            top_predictions["ExplanationStatus"] = "READY_TOP_N"
                            top_predictions["CandidateCount"] = len(predictions_df)
                            repository.write_predictions(top_predictions)
                            top_provider_ids = set(top_predictions["ProviderSalesforceId"].astype(str))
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
                                "stage1_shap_rows": len(top_predictions) * len(FEATURE_COLS) if shap_persisted else 0,
                                "remaining_prediction_rows": len(remaining_predictions_df),
                                "stage2_status": "QUEUED" if len(remaining_predictions_df) else "COMPLETE",
                            }
                            # Return the immediately available top-N rows. The
                            # remaining rows are persisted on a separate connection.
                            response = build_response(top_predictions, [])
                            if not remaining_predictions_df.empty:
                                if settings.async_remaining_persistence:
                                    _persistence_executor.submit(_persist_remaining_batches, remaining_predictions_df, feature_df, feature_audit_rows, settings, len(predictions_df))
                                else:
                                    _persist_remaining_batches(remaining_predictions_df, feature_df, feature_audit_rows, settings, len(predictions_df))
                            repository.write_timings(recorder.as_dicts())
                    else:
                        stage["row_count"] = response.CandidateCount
                        stage["status"] = "SKIPPED"
                        logger.info("Output persistence disabled for run %s order %s.", inference_run_id, order_id)

            total_stage["row_count"] = response.CandidateCount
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
