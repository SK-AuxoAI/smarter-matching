from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from app.config import Settings
from app.mappings import build_mapping_pairs, direct_tokens, token_match_series, tokenize_series
from app.repository import HistoricalBundle


ID_COLS = ["OrderSalesforceId", "ProviderSalesforceId", "EntryDate", "is_presented"]
NUMERIC_AND_BINARY_COLS = [
    "assignment_type_match",
    "shift_type_match",
    "location_type_match",
    "locums_only",
    "geographic_preference_match",
    "active_license_state_match",
    "distance_from_job_miles",
    "cv_recency",
    "backdoor_recent",
    "present_history",
    "job_response",
    "board_certification_match",
    "imlc_flag",
    "order_daily_rate",
    "rate_vs_historical_presents",
    "axuall_years_experience",
    "axuall_procedure_count_12m",
    "specialty_match_tier",
    "order_duration_days",
    "presented_short_duration_24m",
    "presented_long_duration_24m",
    "presented_outside_preferred_states_24m",
    "sf_task_count_12m",
]
CATEGORICAL_COLS = ["risk_decision", "cred_status"]
FEATURE_COLS = NUMERIC_AND_BINARY_COLS + CATEGORICAL_COLS
TEMPORARY_COMPATIBILITY_FIELDS = {"backdoor_recent", "risk_decision", "cred_status"}
PROCESSING_STATUSES = {"App Sent", "App Requested", "In Process", "App Received"}


@dataclass
class FeatureBuildResult:
    feature_df: pd.DataFrame
    missing_features_by_provider: dict[str, list[str]]
    feature_completeness_by_provider: dict[str, str]


def load_feature_contract(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def _normalize_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool).astype("float32")


US_STATES = {
    "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA","HI","IA","ID","IL","IN",
    "KS","KY","LA","MA","MD","ME","MI","MN","MO","MS","MT","NC","ND","NE","NH",
    "NJ","NM","NV","NY","OH","OK","OR","PA","RI","SC","SD","TN","TX","UT","VA",
    "VT","WA","WI","WV","WY","DC",
}
STATE_NAMES = {
    "ALABAMA":"AL", "ALASKA":"AK", "ARIZONA":"AZ", "ARKANSAS":"AR", "CALIFORNIA":"CA",
    "COLORADO":"CO", "CONNECTICUT":"CT", "DELAWARE":"DE", "FLORIDA":"FL", "GEORGIA":"GA",
    "HAWAII":"HI", "IDAHO":"ID", "ILLINOIS":"IL", "INDIANA":"IN", "IOWA":"IA", "KANSAS":"KS",
    "KENTUCKY":"KY", "LOUISIANA":"LA", "MAINE":"ME", "MARYLAND":"MD", "MASSACHUSETTS":"MA",
    "MICHIGAN":"MI", "MINNESOTA":"MN", "MISSISSIPPI":"MS", "MISSOURI":"MO", "MONTANA":"MT",
    "NEBRASKA":"NE", "NEVADA":"NV", "NEW HAMPSHIRE":"NH", "NEW JERSEY":"NJ", "NEW MEXICO":"NM",
    "NEW YORK":"NY", "NORTH CAROLINA":"NC", "NORTH DAKOTA":"ND", "OHIO":"OH", "OKLAHOMA":"OK",
    "OREGON":"OR", "PENNSYLVANIA":"PA", "RHODE ISLAND":"RI", "SOUTH CAROLINA":"SC", "SOUTH DAKOTA":"SD",
    "TENNESSEE":"TN", "TEXAS":"TX", "UTAH":"UT", "VERMONT":"VT", "VIRGINIA":"VA", "WASHINGTON":"WA",
    "WEST VIRGINIA":"WV", "WISCONSIN":"WI", "WYOMING":"WY", "DISTRICT OF COLUMBIA":"DC",
}


@lru_cache(maxsize=8192)
def _state_tokens_cached(raw: str) -> frozenset[str]:
    # Accept either two-letter codes or full state names.  Multi-word names
    # are checked before tokenization so "New York" remains one state.
    states = {code for name, code in STATE_NAMES.items() if name in raw}
    tokens = re.split(r"[,\-;\s]+", raw)
    states.update(token for token in tokens if token in US_STATES)
    return frozenset(states)


def _state_tokens(value: object) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return set(_state_tokens_cached(str(value).upper()))


def _haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    lat1_rad = np.radians(pd.to_numeric(lat1, errors="coerce"))
    lon1_rad = np.radians(pd.to_numeric(lon1, errors="coerce"))
    lat2_rad = np.radians(pd.to_numeric(lat2, errors="coerce"))
    lon2_rad = np.radians(pd.to_numeric(lon2, errors="coerce"))
    hav = np.sin((lat2_rad - lat1_rad) / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin((lon2_rad - lon1_rad) / 2.0) ** 2
    return pd.Series(3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0))), index=lat1.index)


def build_feature_matrix(
    candidates_df: pd.DataFrame,
    historical: HistoricalBundle,
    assignment_mapping_df: pd.DataFrame,
    shift_mapping_df: pd.DataFrame,
    location_mapping_df: pd.DataFrame,
    settings: Settings,
) -> FeatureBuildResult:
    if candidates_df.empty:
        raise ValueError("No candidate rows were generated.")

    df = candidates_df.copy()
    # The optimized SQL path supplies the crosswalk tier.  Keep the feature
    # contract stable for test/fallback repositories that do not supply it.
    if "specialty_match_tier" not in df.columns:
        df["specialty_match_tier"] = np.nan
    df["EntryDate"] = _to_datetime(df["EntryDate"])
    ref_date = df["EntryDate"].iloc[0]
    provider_ids = df["ProviderSalesforceId"].astype(str)
    missing_features_by_provider = {provider_id: [] for provider_id in provider_ids}
    feature_completeness_by_provider = {provider_id: "complete" for provider_id in provider_ids}
    provider_context = getattr(historical, "provider_context", pd.DataFrame()).copy()
    if not provider_context.empty and "ProviderSalesforceId" in provider_context.columns:
        provider_context["ProviderSalesforceId"] = provider_context["ProviderSalesforceId"].astype(str)
        provider_context = provider_context.drop_duplicates("ProviderSalesforceId").set_index("ProviderSalesforceId")

    assignment_active = assignment_mapping_df[assignment_mapping_df["is_active"].fillna(True).astype(bool)] if "is_active" in assignment_mapping_df else assignment_mapping_df
    shift_active = shift_mapping_df[shift_mapping_df["is_active"].fillna(True).astype(bool)] if "is_active" in shift_mapping_df else shift_mapping_df
    location_active = location_mapping_df[location_mapping_df["is_active"].fillna(True).astype(bool)] if "is_active" in location_mapping_df else location_mapping_df
    assignment_pairs = build_mapping_pairs(assignment_active)
    shift_pairs = build_mapping_pairs(shift_active)
    location_pairs = build_mapping_pairs(location_active)

    order_assignment_tokens = tokenize_series(df["order_Assignment_Type__c"])
    clinician_assignment_tokens = tokenize_series(df["clin_Assignment_Type__c"])
    df["assignment_type_match"] = token_match_series(order_assignment_tokens, clinician_assignment_tokens, assignment_pairs)

    order_shift_tokens = tokenize_series(df["order_Shift_Type__c"])
    clinician_shift_tokens = tokenize_series(df["clin_Shift_Type__c"])
    df["shift_type_match"] = token_match_series(order_shift_tokens, clinician_shift_tokens, shift_pairs)

    order_location_tokens = tokenize_series(df["order_Location_Type__c"])
    clinician_location_tokens = tokenize_series(df["clin_Location_Type__c"])
    df["location_type_match"] = token_match_series(order_location_tokens, clinician_location_tokens, location_pairs)

    df["locums_only"] = _normalize_bool(df["clin_Locums_Only__c"])
    # v1.6.2 uses the order's Salesforce shipping state.  Keep the account
    # location as a compatibility fallback for older SQL mirrors.
    shipping_state = df.get("order_Shipping_State__c", pd.Series(index=df.index, dtype=object))
    shipping_state = shipping_state.where(shipping_state.notna() & shipping_state.astype(str).str.strip().ne(""), df.get("order_account_ShippingState", pd.Series(index=df.index, dtype=object)))
    order_states = shipping_state.map(_state_tokens)
    clinician_geo_states = df["clin_Geographic_Preferences__c"].map(_state_tokens)
    df["geographic_preference_match"] = [float(bool(order_state & provider_state)) for order_state, provider_state in zip(order_states, clinician_geo_states)]
    # Date-qualified Axuall licenses are authoritative.  When no qualifying
    # Axuall rows exist for an NPI, fall back to Salesforce active-license
    # states already present on the clinician record.
    license_source = historical.licenses.copy()
    axuall_states: dict[str, set[str]] = {}
    if not license_source.empty:
        def first_col(frame: pd.DataFrame, names: list[str]) -> str | None:
            return next((name for name in names if name in frame.columns), None)
        npi_col = first_col(license_source, ["npi", "NPI", "Npi"])
        state_col = first_col(license_source, ["state_abbrev", "State", "state"])
        start_col = first_col(license_source, ["license_start_date", "start_date", "StartDate", "EffectiveDate"])
        end_col = first_col(license_source, ["license_end_date", "end_date", "EndDate", "ExpirationDate"])
        if npi_col and state_col:
            eligible = license_source.copy()
            starts = _to_datetime(eligible[start_col]) if start_col else pd.Series(pd.NaT, index=eligible.index, dtype="datetime64[ns, UTC]")
            ends = _to_datetime(eligible[end_col]) if end_col else pd.Series(pd.NaT, index=eligible.index, dtype="datetime64[ns, UTC]")
            eligible = eligible[(starts.isna() | (starts <= ref_date)) & (ends.isna() | (ends >= ref_date))]
            for npi, group in eligible.groupby(eligible[npi_col].astype(str)):
                states = set().union(*(group[state_col].map(_state_tokens).tolist()))
                if states:
                    axuall_states[npi] = states
    clinician_license_states = df["clin_Licensed_States__c"].map(_state_tokens)
    npis = df["clin_NPI_Number__c"].astype(str)
    df["active_license_state_match"] = [
        float(bool(order_state & axuall_states.get(npi, fallback_states)))
        for order_state, npi, fallback_states in zip(order_states, npis, clinician_license_states)
    ]

    df["distance_from_job_miles"] = _haversine_miles(df["clin_MailingLatitude"], df["clin_MailingLongitude"], df["order_account_ShippingLatitude"], df["order_account_ShippingLongitude"]).astype("float32")

    cv_dates = _to_datetime(df["clin_CV_Received_Date__c"])
    lower_bound = ref_date - pd.DateOffset(months=settings.lookback_months)
    df["cv_recency"] = np.where(cv_dates.isna(), np.nan, np.where((cv_dates >= lower_bound) & (cv_dates <= ref_date), 1.0, 0.0)).astype("float32")

    order_specialty_tokens = df["order_Specialty__c"].map(direct_tokens)
    order_secondary_tokens = df["order_Secondary_Specialty__c"].map(direct_tokens)
    board_tokens = df["clin_Board_Certified_Specialties__c"].map(direct_tokens)
    board_requirement = df["order_Board_Certification_Required__c"].fillna("").astype(str).str.strip().str.lower()
    certification_hits = [float(bool((primary | secondary) & board)) for primary, secondary, board in zip(order_specialty_tokens, order_secondary_tokens, board_tokens)]
    df["board_certification_match"] = np.where(board_requirement.isin(["no", "negotiable"]), 1.0, np.where(board_requirement.eq("yes"), certification_hits, np.nan)).astype("float32")

    has_loq = df["clin_Has_Had_LOQ__c"].fillna("").astype(str).str.strip().str.lower()
    df["imlc_flag"] = np.where(has_loq.str.contains("yes"), 1.0, np.where(has_loq.eq("no"), 0.0, np.nan)).astype("float32")

    df["order_daily_rate"] = pd.to_numeric(df["order_Daily_Rate__c"], errors="coerce")
    df.loc[df["order_daily_rate"] <= 0, "order_daily_rate"] = np.nan
    df["order_daily_rate"] = df["order_daily_rate"].astype("float32")

    training = historical.training.copy()
    if not training.empty:
        training["training_type"] = training.get("training_type", pd.Series(dtype=str)).fillna("").astype(str).str.strip().str.lower()
        training = training.loc[training["training_type"].ne("medical school")].copy()
        training["training_years_start"] = pd.to_numeric(training.get("training_years_start"), errors="coerce")
        first_training = training.groupby(training.get("npi").astype(str))["training_years_start"].min().dropna()
        # Reindex once and perform the arithmetic as a vector operation.  The
        # previous per-row callback was expensive for large candidate sets.
        training_start = first_training.reindex(df["clin_NPI_Number__c"].astype(str))
        experience = ref_date.year - training_start
        df["axuall_years_experience"] = experience.to_numpy(dtype="float32", na_value=np.nan)
    else:
        df["axuall_years_experience"] = np.nan

    def distinct_code_count(source_df: pd.DataFrame, code_column: str) -> pd.Series:
        if source_df.empty:
            return pd.Series(dtype="float32")
        frame = source_df.copy()
        frame["last_claim_date"] = _to_datetime(frame.get("last_claim_date"))
        frame = frame.loc[frame["last_claim_date"].notna() & (frame["last_claim_date"] < ref_date) & (frame["last_claim_date"] >= ref_date - pd.DateOffset(months=12))].copy()
        grouped = frame.groupby(frame.get("npi").astype(str))[code_column].nunique()
        return grouped.astype("float32")

    if "procedure_count_12m" in historical.procedures.columns:
        procedure_counts = (
            historical.procedures.assign(npi=historical.procedures["npi"].astype(str))
            .set_index("npi")["procedure_count_12m"]
            .astype("float32")
        )
    else:
        procedure_counts = distinct_code_count(historical.procedures, "procedure_code")
    df["axuall_procedure_count_12m"] = df["clin_NPI_Number__c"].astype(str).map(procedure_counts).astype("float32")
    # Diagnosis telemetry is retained in the historical bundle for compatibility,
    # but is not part of the v1.6.2 model contract.

    tasks = historical.tasks.copy()
    if not provider_context.empty and "backdoor_recent" in provider_context:
        df["backdoor_recent"] = provider_ids.map(provider_context["backdoor_recent"]).fillna(0.0).astype("float32")
    elif not tasks.empty and "Backdoor__c" in tasks:
        tasks["CreatedDate"] = _to_datetime(tasks.get("CreatedDate"))
        recent_tasks = tasks.loc[tasks["Backdoor__c"].fillna(False).astype(bool) & tasks["CreatedDate"].notna() & (tasks["CreatedDate"] < ref_date) & (tasks["CreatedDate"] >= ref_date - pd.DateOffset(months=settings.lookback_months))].copy()
        backdoor_providers = set(recent_tasks.get("WhoId").astype(str))
        df["backdoor_recent"] = df["ProviderSalesforceId"].astype(str).isin(backdoor_providers).astype("float32")
    else:
        df["backdoor_recent"] = 0.0
        for provider_id in missing_features_by_provider:
            missing_features_by_provider[provider_id].append("backdoor_recent")
            feature_completeness_by_provider[provider_id] = settings.feature_completeness_mode

    presents = historical.presents.copy()
    if not presents.empty:
        presents["PresentDate"] = _to_datetime(presents.get("PresentDate"))
        recent_presents = presents.loc[presents["PresentDate"].notna() & (presents["PresentDate"] < ref_date) & (presents["PresentDate"] >= ref_date - pd.DateOffset(months=settings.lookback_months))].copy()
        present_providers = set(recent_presents.get("ProviderSalesforceId").astype(str))
        df["present_history"] = df["ProviderSalesforceId"].astype(str).isin(present_providers).astype("float32")

        orders = historical.orders.copy()
        if not orders.empty and "Id" in orders and "Daily_Rate__c" in orders:
            orders_lookup = orders[["Id", "Daily_Rate__c"]].copy()
            orders_lookup["Daily_Rate__c"] = pd.to_numeric(orders_lookup["Daily_Rate__c"], errors="coerce")
            merged_presents = recent_presents.merge(orders_lookup, left_on="PresentOrderId", right_on="Id", how="left")
            merged_presents = merged_presents.loc[merged_presents["Daily_Rate__c"].notna() & (merged_presents["Daily_Rate__c"] > 0)].copy()
            merged_presents = merged_presents.loc[merged_presents["PresentOrderId"].astype(str) != str(df["OrderSalesforceId"].iloc[0])].copy()
            merged_presents = merged_presents.sort_values(["ProviderSalesforceId", "PresentDate"], ascending=[True, False]).groupby("ProviderSalesforceId").head(3)
            present_avg = merged_presents.groupby("ProviderSalesforceId")["Daily_Rate__c"].mean()
            provider_ids_for_rate = df["ProviderSalesforceId"].astype(str)
            provider_rate = df.groupby(provider_ids_for_rate)["order_daily_rate"].first()
            current_rate = provider_ids_for_rate.map(provider_rate)
            historical_rate = provider_ids_for_rate.map(present_avg)
            valid_rate = current_rate.notna() & historical_rate.gt(0)
            df["rate_vs_historical_presents"] = (
                (current_rate / historical_rate).where(valid_rate)
                .astype("float32")
            )
        else:
            df["rate_vs_historical_presents"] = np.nan
    else:
        df["present_history"] = 0.0
        df["rate_vs_historical_presents"] = np.nan

    job_responses = historical.job_responses.copy()
    if not job_responses.empty:
        job_responses["DateofResponse"] = _to_datetime(job_responses.get("DateofResponse"))
        cutoff_mask = job_responses["DateofResponse"] <= ref_date if settings.job_response_inclusive else job_responses["DateofResponse"] < ref_date
        matching_order = job_responses.get("OrderSalesforceId").astype(str).eq(str(df["OrderSalesforceId"].iloc[0]))
        responders = set(job_responses.loc[job_responses["DateofResponse"].notna() & cutoff_mask & matching_order, "ProviderSalesforceId"].astype(str))
        df["job_response"] = df["ProviderSalesforceId"].astype(str).isin(responders).astype("float32")
    else:
        df["job_response"] = 0.0

    risk_reviews = historical.risk_reviews.copy()
    if not provider_context.empty and "risk_decision" in provider_context:
        df["risk_decision"] = provider_ids.map(provider_context["risk_decision"]).fillna("None")
    elif not risk_reviews.empty:
        risk_reviews["EndDate"] = _to_datetime(risk_reviews.get("EndDate"))
        risk_reviews = risk_reviews.loc[risk_reviews["EndDate"].notna() & (risk_reviews["EndDate"] < ref_date)].copy()
        risk_reviews = risk_reviews.sort_values(["ProviderSalesforceId", "EndDate", "RiskDecision"], ascending=[True, False, True]).drop_duplicates(subset=["ProviderSalesforceId"], keep="first")
        risk_lookup = risk_reviews.set_index(risk_reviews["ProviderSalesforceId"].astype(str))["RiskDecision"].fillna("None").astype(str).str.strip()
        df["risk_decision"] = df["ProviderSalesforceId"].astype(str).map(risk_lookup).fillna("None")
    else:
        df["risk_decision"] = "Missing"
        for provider_id in missing_features_by_provider:
            missing_features_by_provider[provider_id].append("risk_decision")
            feature_completeness_by_provider[provider_id] = settings.feature_completeness_mode

    credentialing = historical.credentialing.copy()
    # Credentialing does not consistently expose CreatedDate in the SQL copy.
    # ApprovedUntil and CredentialingStatus are sufficient to derive the model
    # feature, so do not mark the source missing merely because CreatedDate is
    # absent.
    if not provider_context.empty and "cred_status" in provider_context:
        df["cred_status"] = provider_ids.map(provider_context["cred_status"]).fillna("Missing")
    elif not credentialing.empty and "ProviderSalesforceId" in credentialing:
        credentialing["ApprovedUntil"] = _to_datetime(credentialing.get("ApprovedUntil"))
        if "CreatedDate" in credentialing:
            credentialing["CreatedDate"] = _to_datetime(credentialing.get("CreatedDate"))
            credentialing = credentialing.loc[credentialing["CreatedDate"].isna() | (credentialing["CreatedDate"] < ref_date)].copy()
            sort_columns = ["ProviderSalesforceId", "ApprovedUntil", "CreatedDate"]
            ascending = [True, False, False]
        else:
            sort_columns = ["ProviderSalesforceId", "ApprovedUntil"]
            ascending = [True, False]
        credentialing = credentialing.sort_values(sort_columns, ascending=ascending).drop_duplicates(subset=["ProviderSalesforceId"], keep="first")

        # Vectorized equivalent of the previous row-wise status function.
        # This avoids a Python callback for every credentialing record while
        # preserving the original precedence rules.
        approved_until = credentialing["ApprovedUntil"]
        credential_status = credentialing["CredentialingStatus"].fillna("").astype(str).str.strip()
        credentialing["cred_status"] = np.select(
            [
                approved_until.notna() & approved_until.gt(ref_date),
                approved_until.notna() & approved_until.le(ref_date),
                credential_status.isin(PROCESSING_STATUSES),
            ],
            ["Credentialed", "Previously Credentialed", "In Process"],
            default="Not Credentialed",
        )
        cred_lookup = credentialing.set_index(credentialing["ProviderSalesforceId"].astype(str))["cred_status"]
        df["cred_status"] = df["ProviderSalesforceId"].astype(str).map(cred_lookup).fillna("Not Credentialed")
    else:
        df["cred_status"] = "Missing"
        for provider_id in missing_features_by_provider:
            missing_features_by_provider[provider_id].append("cred_status")
            feature_completeness_by_provider[provider_id] = settings.feature_completeness_mode

    # v1.6.2 order-duration and presentation-history features.
    start_series = df.get("order_Start__c", pd.Series(pd.NaT, index=df.index))
    end_series = df.get("order_End__c", pd.Series(pd.NaT, index=df.index))
    start_dates = _to_datetime(start_series)
    end_dates = _to_datetime(end_series)
    duration_days = (end_dates.dt.normalize() - start_dates.dt.normalize()).dt.days
    df["order_duration_days"] = duration_days.where(duration_days >= 0).astype("float32")

    df["presented_short_duration_24m"] = np.nan
    df["presented_long_duration_24m"] = np.nan
    df["presented_outside_preferred_states_24m"] = np.nan
    presents = historical.presents.copy()
    if not presents.empty and {"ProviderSalesforceId", "PresentDate", "PresentOrderId"}.issubset(presents.columns):
        presents["PresentDate"] = _to_datetime(presents["PresentDate"])
        presents = presents.loc[
            presents["PresentDate"].notna()
            & (presents["PresentDate"] < ref_date)
            & (presents["PresentDate"] >= ref_date - pd.DateOffset(months=settings.lookback_months))
            & (presents["PresentOrderId"].astype(str) != str(df["OrderSalesforceId"].iloc[0]))
        ].copy()
        if not presents.empty and not historical.orders.empty:
            history_orders = historical.orders.copy()
            history_orders["StartDate"] = _to_datetime(history_orders.get("StartDate"))
            history_orders["EndDate"] = _to_datetime(history_orders.get("EndDate"))
            history_orders["duration_days"] = (history_orders["EndDate"].dt.normalize() - history_orders["StartDate"].dt.normalize()).dt.days
            history_orders["duration_days"] = history_orders["duration_days"].where(history_orders["duration_days"] >= 0)
            history_orders["history_states"] = history_orders.get("ShippingState", pd.Series(index=history_orders.index)).map(_state_tokens)
            joined = presents.merge(history_orders, left_on="PresentOrderId", right_on="Id", how="left")
            preferred = _state_tokens(df["clin_Geographic_Preferences__c"].iloc[0])
            comparable_duration = joined["duration_days"].notna()
            if comparable_duration.any():
                df["presented_short_duration_24m"] = float((joined.loc[comparable_duration, "duration_days"] < 30).any())
                df["presented_long_duration_24m"] = float((joined.loc[comparable_duration, "duration_days"] > 90).any())
            comparable_states = joined["history_states"].map(lambda states: bool(states) and bool(preferred)).astype(bool)
            if comparable_states.any():
                df["presented_outside_preferred_states_24m"] = float(joined.loc[comparable_states, "history_states"].map(lambda states: not bool(states & preferred)).any())

    task_source = getattr(historical, "sf_tasks", pd.DataFrame())
    if not provider_context.empty and "sf_task_count_12m" in provider_context:
        df["sf_task_count_12m"] = provider_ids.map(provider_context["sf_task_count_12m"]).fillna(0.0).astype("float32")
    else:
        df["sf_task_count_12m"] = 0.0
    if provider_context.empty and not task_source.empty and {"WhoId", "CreatedDate"}.issubset(task_source.columns):
        task_source = task_source.copy()
        if "IsDeleted" in task_source.columns:
            deleted = task_source["IsDeleted"].fillna(False).astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
            task_source = task_source.loc[~deleted].copy()
        task_source["CreatedDate"] = _to_datetime(task_source["CreatedDate"])
        task_window = task_source.loc[
            task_source["CreatedDate"].notna()
            & (task_source["CreatedDate"] < ref_date)
            & (task_source["CreatedDate"] >= ref_date - pd.DateOffset(months=12))
        ]
        task_id_col = next((name for name in ["Id", "SalesforceId", "UniqueId"] if name in task_window.columns), None)
        if task_id_col:
            counts = task_window.assign(_who=task_window["WhoId"].astype(str)).groupby("_who")[task_id_col].nunique()
        else:
            counts = task_window.groupby(task_window["WhoId"].astype(str)).size()
        df["sf_task_count_12m"] = df["ProviderSalesforceId"].astype(str).map(counts).fillna(0.0).astype("float32")

    for col in NUMERIC_AND_BINARY_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("Missing").astype(str).str.strip().replace({"": "Missing", "nan": "Missing", "None": "Missing", "null": "Missing"})

    result = df[ID_COLS + FEATURE_COLS].copy()
    result["FeatureCompleteness"] = result["ProviderSalesforceId"].astype(str).map(feature_completeness_by_provider)
    result["MissingFeatures"] = result["ProviderSalesforceId"].astype(str).map(
        missing_features_by_provider.get
    )
    result["MissingFeatures"] = result["MissingFeatures"].map(
        lambda value: value if isinstance(value, list) else []
    )
    return FeatureBuildResult(
        feature_df=result,
        missing_features_by_provider=missing_features_by_provider,
        feature_completeness_by_provider=feature_completeness_by_provider,
    )
