from __future__ import annotations

from datetime import datetime

import pandas as pd
from pydantic import BaseModel

from app.features import FEATURE_COLS


class RecommendationItemBase(BaseModel):
    # Legacy names are retained for existing consumers.
    ProviderSalesforceId: str
    PredictionScore: float
    ModelVersion: str
    FeatureCompleteness: str
    MissingFeatures: list[str]
    CreatedAtUtc: datetime

    # Consumer-facing consolidated result fields.
    OrderSalesforceId: str
    InferenceRunId: str
    FeatureVersion: str | None = None
    ScoredTimestamp: datetime
    ResultsLastUpdated: datetime | None = None
    FeatureImportanceJson: dict
    FeatureValuesJson: dict
    MilesToAssignment: float | None = None
    ActiveLicenseStateMatch: float | None = None
    ImlcLoq: float | None = None
    CredentialingStatus: str | None = None
    RiskTier: str | None = None
    BoardCertified: float | None = None
    GeoPreferenceMatch: float | None = None
    PresentedHistory: float | None = None
    ShapStatus: str = "PENDING"


class RecommendationItem(RecommendationItemBase):
    ProviderRank: int


class ProviderOrderRecommendationItem(RecommendationItemBase):
    OrderRank: int


class RecommendationResponse(BaseModel):
    InferenceRunId: str
    OrderSalesforceId: str
    ModelVersion: str
    FeatureCompleteness: str
    CandidateCount: int
    Recommendations: list[RecommendationItem]
    Timings: list[dict]
    TimingSummary: dict
    OutputPersistence: dict


class ProviderOrderRecommendationResponse(BaseModel):
    InferenceRunId: str
    ProviderSalesforceId: str
    ModelVersion: str
    FeatureCompleteness: str
    CandidateCount: int
    Recommendations: list[ProviderOrderRecommendationItem]
    Timings: list[dict]
    TimingSummary: dict
    OutputPersistence: dict


def build_empty_response(
    inference_run_id: str,
    order_id: str,
    model_version: str,
    feature_completeness: str,
    timings: list[dict],
    timing_summary: dict | None = None,
    output_persistence: dict | None = None,
) -> RecommendationResponse:
    return RecommendationResponse(
        InferenceRunId=inference_run_id,
        OrderSalesforceId=order_id,
        ModelVersion=model_version,
        FeatureCompleteness=feature_completeness,
        CandidateCount=0,
        Recommendations=[],
        Timings=timings,
        TimingSummary=timing_summary or {},
        OutputPersistence=output_persistence or {},
    )


def build_response(
    predictions_df: pd.DataFrame,
    timings: list[dict],
    timing_summary: dict | None = None,
    output_persistence: dict | None = None,
    feature_df: pd.DataFrame | None = None,
    shap_rows: list[dict] | None = None,
    shap_status: str = "COMPUTED",
    item_model: type[RecommendationItemBase] = RecommendationItem,
    rank_field: str = "ProviderRank",
    response_model: type[BaseModel] = RecommendationResponse,
) -> RecommendationResponse:
    if predictions_df.empty:
        raise ValueError("No predictions generated.")
    first = predictions_df.iloc[0]
    feature_lookup = {}
    if feature_df is not None and not feature_df.empty:
        feature_lookup = {
            (str(row.OrderSalesforceId), str(row.ProviderSalesforceId)): row._asdict()
            for row in feature_df.itertuples(index=False)
        }
    shap_lookup: dict[tuple[str, str], dict] = {}
    for shap_row in shap_rows or []:
        key = (
            str(shap_row.get("OrderSalesforceId", "")),
            str(shap_row.get("ProviderSalesforceId", "")),
        )
        if shap_row.get("ShapValues"):
            shap_lookup[key] = dict(shap_row["ShapValues"])
        elif shap_row.get("FeatureName"):
            shap_lookup.setdefault(key, {})[str(shap_row["FeatureName"])] = shap_row.get("ShapValue")

    def clean(value):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if hasattr(value, "item"):
            return value.item()
        return value

    def feature_payload(order_id: str, provider_id: str) -> dict:
        source = feature_lookup.get((order_id, provider_id), {})
        return {name: clean(source.get(name)) for name in FEATURE_COLS if name in source}

    def value(order_id: str, provider_id: str, name: str):
        source = feature_lookup.get((order_id, provider_id), {})
        return clean(source.get(name))

    items = []
    for row in predictions_df.itertuples(index=False):
        provider_id = str(row.ProviderSalesforceId)
        order_id = str(row.OrderSalesforceId)
        scored_at = pd.to_datetime(row.CreatedAtUtc, utc=True).to_pydatetime()
        values = feature_payload(order_id, provider_id)
        shap_values = {name: clean(value) for name, value in shap_lookup.get((order_id, provider_id), {}).items()}
        item_values = dict(
            ProviderSalesforceId=provider_id,
            PredictionScore=float(row.PredictionScore),
            ModelVersion=str(row.ModelVersion),
            FeatureCompleteness=str(row.FeatureCompleteness),
            MissingFeatures=list(row.MissingFeatures),
            CreatedAtUtc=scored_at,
            OrderSalesforceId=str(row.OrderSalesforceId),
            InferenceRunId=str(row.InferenceRunId),
            FeatureVersion=clean(getattr(row, "FeatureVersion", None)),
            ScoredTimestamp=scored_at,
            ResultsLastUpdated=scored_at,
            FeatureImportanceJson=shap_values,
            FeatureValuesJson=values,
            MilesToAssignment=value(order_id, provider_id, "distance_from_job_miles"),
            ActiveLicenseStateMatch=value(order_id, provider_id, "active_license_state_match"),
            ImlcLoq=value(order_id, provider_id, "imlc_flag"),
            CredentialingStatus=value(order_id, provider_id, "cred_status"),
            RiskTier=value(order_id, provider_id, "risk_decision"),
            BoardCertified=value(order_id, provider_id, "board_certification_match"),
            GeoPreferenceMatch=value(order_id, provider_id, "geographic_preference_match"),
            PresentedHistory=value(order_id, provider_id, "present_history"),
            ShapStatus=shap_status if shap_values else "PENDING",
        )
        item_values[rank_field] = int(row.ProviderRank)
        items.append(item_model(**item_values))
    response_values = dict(
        InferenceRunId=str(first.InferenceRunId),
        ModelVersion=str(first.ModelVersion),
        FeatureCompleteness=str(first.FeatureCompleteness),
        CandidateCount=int(len(predictions_df)),
        Recommendations=items,
        Timings=timings,
        TimingSummary=timing_summary or {},
        OutputPersistence=output_persistence or {},
    )
    if response_model is ProviderOrderRecommendationResponse:
        response_values["ProviderSalesforceId"] = str(first.ProviderSalesforceId)
    else:
        response_values["OrderSalesforceId"] = str(first.OrderSalesforceId)
    return response_model(**response_values)


def build_provider_response(
    predictions_df: pd.DataFrame,
    timings: list[dict],
    *,
    feature_df: pd.DataFrame | None = None,
    shap_rows: list[dict] | None = None,
    timing_summary: dict | None = None,
    output_persistence: dict | None = None,
    candidate_count: int | None = None,
) -> ProviderOrderRecommendationResponse:
    if predictions_df.empty:
        raise ValueError("No predictions generated.")
    order_response = build_response(
        predictions_df,
        timings,
        feature_df=feature_df,
        shap_rows=shap_rows,
        timing_summary=timing_summary,
        output_persistence=output_persistence,
        item_model=ProviderOrderRecommendationItem,
        rank_field="OrderRank",
        response_model=ProviderOrderRecommendationResponse,
    )
    first = predictions_df.iloc[0]
    return ProviderOrderRecommendationResponse(
        InferenceRunId=str(first.InferenceRunId),
        ProviderSalesforceId=str(first.ProviderSalesforceId),
        ModelVersion=str(first.ModelVersion),
        FeatureCompleteness=str(first.FeatureCompleteness),
        CandidateCount=int(len(predictions_df) if candidate_count is None else candidate_count),
        Recommendations=order_response.Recommendations,
        Timings=timings,
        TimingSummary=timing_summary or {},
        OutputPersistence=output_persistence or {},
    )
