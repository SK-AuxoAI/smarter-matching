from __future__ import annotations

from datetime import datetime

import pandas as pd
from pydantic import BaseModel


class RecommendationItem(BaseModel):
    ProviderSalesforceId: str
    PredictionScore: float
    ProviderRank: int
    ModelVersion: str
    FeatureCompleteness: str
    MissingFeatures: list[str]
    CreatedAtUtc: datetime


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
) -> RecommendationResponse:
    if predictions_df.empty:
        raise ValueError("No predictions generated.")
    first = predictions_df.iloc[0]
    items = [
        RecommendationItem(
            ProviderSalesforceId=str(row.ProviderSalesforceId),
            PredictionScore=float(row.PredictionScore),
            ProviderRank=int(row.ProviderRank),
            ModelVersion=str(row.ModelVersion),
            FeatureCompleteness=str(row.FeatureCompleteness),
            MissingFeatures=list(row.MissingFeatures),
            CreatedAtUtc=pd.to_datetime(row.CreatedAtUtc, utc=True).to_pydatetime(),
        )
        for row in predictions_df.itertuples(index=False)
    ]
    return RecommendationResponse(
        InferenceRunId=str(first.InferenceRunId),
        OrderSalesforceId=str(first.OrderSalesforceId),
        ModelVersion=str(first.ModelVersion),
        FeatureCompleteness=str(first.FeatureCompleteness),
        CandidateCount=int(len(predictions_df)),
        Recommendations=items,
        Timings=timings,
        TimingSummary=timing_summary or {},
        OutputPersistence=output_persistence or {},
    )
