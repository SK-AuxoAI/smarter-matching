from __future__ import annotations

import pandas as pd

from app.mappings import normalized_scalar


def _truthy(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def _nonblank(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def normalize_order(order_df: pd.DataFrame) -> pd.DataFrame:
    if order_df.empty:
        raise ValueError("No order found.")
    order = order_df.iloc[[0]].copy()
    order["EntryDate"] = pd.to_datetime(order["EntryDate"], errors="coerce")
    if order["EntryDate"].isna().all():
        order["EntryDate"] = pd.Timestamp.utcnow().normalize()
    return order


def apply_provider_eligibility(clinicians_df: pd.DataFrame) -> pd.DataFrame:
    df = clinicians_df.copy()
    provider_mask = df["RecordTypeName"].fillna("").astype(str).str.strip().str.lower().eq("provider")
    active_mask = df["ProviderStatus"].fillna("").astype(str).str.strip().str.lower().eq("active")
    not_deleted = ~df["IsDeleted"].fillna(False).astype(bool)
    preference_allowed = ~df["PreferenceStatus"].fillna("").astype(str).str.strip().str.lower().isin(["not qualified", "not interested"])
    contact_status_allowed = ~df["ContactStatus"].fillna("").astype(str).str.strip().str.lower().isin(["deceased", "do not contact"])
    dnc_allowed = ~_truthy(df["DoNotCall"])
    death_allowed = ~_truthy(df["HasDeathCertificate"])
    contact_available = _nonblank(df["HomePhone"]) | _nonblank(df["MobilePhone"]) | _nonblank(df["Email"])
    return df.loc[provider_mask & active_mask & not_deleted & preference_allowed & contact_status_allowed & dnc_allowed & death_allowed & contact_available].copy()


def _normalized_level(series: pd.Series) -> pd.Series:
    normalized = series.fillna("").astype(str).map(normalized_scalar)
    return pd.Series(
        pd.NA,
        index=series.index,
        dtype="object",
    ).mask(normalized.str.contains(r"(^|[^a-z])(md|do|physician|doctor)([^a-z]|$)", regex=True), "PHYSICIAN").mask(
        normalized.str.contains(r"(^|[^a-z])(np|pa|crna|advanced practitioner|advanced practice)([^a-z]|$)", regex=True),
        "ADVANCED_PRACTICE",
    )


def _normalized_title(series: pd.Series) -> pd.Series:
    normalized = series.fillna("").astype(str).map(normalized_scalar)
    return pd.Series(
        pd.NA,
        index=series.index,
        dtype="object",
    ).mask(normalized.str.contains(r"(^|[^a-z])(md|do)([^a-z]|$)", regex=True), "PHYSICIAN").mask(
        normalized.str.contains(r"(^|[^a-z])(np|pa|crna)([^a-z]|$)", regex=True),
        "ADVANCED_PRACTICE",
    )


def apply_order_provider_compatibility(order_df: pd.DataFrame, clinicians_df: pd.DataFrame) -> pd.DataFrame:
    order = order_df.iloc[0]
    df = clinicians_df.copy()
    order_level = _normalized_level(pd.Series([order.get("order_Provider_Level__c")])).iloc[0]
    order_title = _normalized_title(pd.Series([order.get("order_Provider_Title__c")])).iloc[0]
    provider_levels = _normalized_level(df["clin_Provider_Level__c"])
    provider_titles = _normalized_title(df["clin_Provider_Title__c"])
    return df.loc[provider_levels.eq(order_level) & provider_titles.eq(order_title)].copy()


def create_candidate_pairs(order_df: pd.DataFrame, clinicians_df: pd.DataFrame) -> pd.DataFrame:
    if clinicians_df.empty:
        return pd.DataFrame(columns=list(order_df.columns) + list(clinicians_df.columns))
    order = order_df.iloc[0].to_dict()
    candidates = clinicians_df.copy()
    for key, value in order.items():
        candidates[key] = value
    candidates["is_presented"] = False
    return candidates


def create_provider_order_pairs(provider_df: pd.DataFrame, orders_df: pd.DataFrame) -> pd.DataFrame:
    """Create the canonical pair frame for Provider -> Order matching.

    The resulting columns intentionally follow the same contract as
    ``create_candidate_pairs``: one row per order/provider pair with the
    order columns and clinician columns available to the shared feature
    builder.
    """
    if provider_df.empty or orders_df.empty:
        return pd.DataFrame(columns=list(orders_df.columns) + list(provider_df.columns))
    provider = provider_df.iloc[0].to_dict()
    pairs = orders_df.copy()
    for key, value in provider.items():
        pairs[key] = value
    pairs["is_presented"] = False
    return pairs
