from __future__ import annotations

import pandas as pd

from app.mappings import direct_tokens, normalized_scalar


def _provider_specialty_sets(provider_specialties_df: pd.DataFrame) -> pd.DataFrame:
    if provider_specialties_df.empty:
        return pd.DataFrame(columns=["ProviderSalesforceId", "_specialties", "_specialty_preference"])
    df = provider_specialties_df.copy()
    df["_clinician_specialty"] = df["Specialty__c"].map(normalized_scalar)
    df["_specialty_preference"] = df.get("Provider_Preference__c", pd.Series(index=df.index, dtype="object")).map(normalized_scalar)
    df = df.loc[df["_clinician_specialty"].ne("")].copy()
    grouped = df.groupby("ProviderSalesforceId", as_index=False).agg(
        _specialties=("_clinician_specialty", lambda values: sorted(set(values))),
        _specialty_preference=("_specialty_preference", lambda values: sorted({value for value in values if value})),
    )
    return grouped


def apply_specialty_filter(
    clinicians_df: pd.DataFrame,
    order_df: pd.DataFrame,
    provider_specialties_df: pd.DataFrame,
    specialty_crosswalk_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    order = order_df.iloc[0]
    order_tokens = direct_tokens(order.get("order_Specialty__c"))
    if not order_tokens:
        raise ValueError("Order specialty is required.")

    providers = clinicians_df.merge(_provider_specialty_sets(provider_specialties_df), on="ProviderSalesforceId", how="inner")
    if providers.empty:
        return providers.assign(specialty_match_tier=pd.Series(dtype="float32"))

    crosswalk = specialty_crosswalk_df.copy()
    if not crosswalk.empty:
        crosswalk["order_specialty_norm"] = crosswalk["order_specialty_norm"].map(normalized_scalar)
        crosswalk["clinician_specialty_norm"] = crosswalk["clinician_specialty_norm"].map(normalized_scalar)
        crosswalk["specialty_match_tier"] = pd.to_numeric(crosswalk["specialty_match_tier"], errors="coerce")
        crosswalk = crosswalk.loc[
            crosswalk["is_active"].fillna(False).astype(bool)
            & crosswalk["order_specialty_norm"].ne("")
            & crosswalk["clinician_specialty_norm"].ne("")
            & crosswalk["specialty_match_tier"].notna()
        ].copy()

    crosswalk_lookup: dict[str, list[tuple[str, float]]] = {}
    for clinician_specialty, order_specialty, tier in crosswalk[["clinician_specialty_norm", "order_specialty_norm", "specialty_match_tier"]].itertuples(index=False, name=None):
        crosswalk_lookup.setdefault(clinician_specialty, []).append((order_specialty, float(tier)))

    def compute_tier(specialties: list[str]) -> float:
        specialty_set = set(specialties)
        if not crosswalk_lookup:
            return 0.0
        best = 0.0
        for specialty in specialty_set:
            for mapped_order_specialty, tier in crosswalk_lookup.get(specialty, []):
                if mapped_order_specialty in order_tokens and tier > best:
                    best = tier
        return float(best)

    providers["specialty_match_tier"] = providers["_specialties"].map(compute_tier).astype("float32")
    practicing_mask = providers["_specialty_preference"].map(lambda prefs: (not prefs) or ("practicing" in set(prefs)))
    return providers.loc[(providers["specialty_match_tier"] >= float(threshold)) & practicing_mask].copy()


def apply_provider_order_filters(
    provider_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    provider_specialties_df: pd.DataFrame,
    specialty_crosswalk_df: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    """Filter orders for one provider using the OPM v1.6.2 pair rules."""
    if provider_df.empty or orders_df.empty:
        return orders_df.iloc[0:0].copy()
    provider = provider_df.iloc[0]
    provider_level = normalized_scalar(provider.get("clin_Provider_Level__c"))
    provider_title = normalized_scalar(provider.get("clin_Provider_Title__c"))

    def token_set(value) -> set[str]:
        return set(direct_tokens(value))

    level_ok = orders_df["order_Provider_Level__c"].map(token_set).map(lambda values: bool(values & token_set(provider_level)))
    title_ok = orders_df["order_Provider_Title__c"].map(token_set).map(lambda values: bool(values & token_set(provider_title)))

    specialties = provider_specialties_df.copy()
    specialties = specialties.loc[
        specialties.get("ProviderSalesforceId", pd.Series(dtype=object)).astype(str).eq(str(provider["ProviderSalesforceId"]))
    ]
    specialty_values = set(specialties.get("Specialty__c", pd.Series(dtype=object)).map(normalized_scalar))
    preferences = set(specialties.get("Provider_Preference__c", pd.Series(dtype=object)).map(normalized_scalar))
    if preferences and "practicing" not in preferences:
        return orders_df.iloc[0:0].copy()

    crosswalk = specialty_crosswalk_df.copy()
    if not crosswalk.empty:
        crosswalk["order_specialty_norm"] = crosswalk["order_specialty_norm"].map(normalized_scalar)
        crosswalk["clinician_specialty_norm"] = crosswalk["clinician_specialty_norm"].map(normalized_scalar)
        crosswalk["specialty_match_tier"] = pd.to_numeric(crosswalk["specialty_match_tier"], errors="coerce")
        crosswalk = crosswalk.loc[crosswalk["is_active"].fillna(False).astype(bool)]
    mapped = crosswalk.loc[crosswalk["clinician_specialty_norm"].isin(specialty_values)] if not crosswalk.empty else crosswalk
    specialty_tiers = dict(zip(mapped["order_specialty_norm"], mapped["specialty_match_tier"])) if not mapped.empty else {}

    def best_tier(row) -> float:
        order_tokens = token_set(row.get("order_Specialty__c")) | token_set(row.get("order_Secondary_Specialty__c"))
        direct = [1.0 for token in order_tokens if token in specialty_values]
        mapped_tiers = [float(specialty_tiers[token]) for token in order_tokens if token in specialty_tiers]
        return max(direct + mapped_tiers, default=0.0)

    result = orders_df.copy()
    result["specialty_match_tier"] = result.apply(best_tier, axis=1).astype("float32")
    return result.loc[level_ok & title_ok & (result["specialty_match_tier"] >= float(threshold))].copy()
