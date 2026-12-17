from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, perf_counter

import pandas as pd

from app.config import Settings
from app.db import executemany, fetch_dataframe
from app.mappings import direct_tokens

logger = logging.getLogger(__name__)

# SQL schemas are stable during a container lifetime.  Sharing this metadata
# across the short-lived worker repositories avoids repeating INFORMATION_SCHEMA
# queries for every historical source connection.
_TABLE_COLUMNS_CACHE: dict[str, set[str]] = {}
_TABLE_EXISTS_CACHE: dict[str, bool] = {}
_MAPPING_CACHE: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}
_MAPPING_CACHE_LOCK = threading.Lock()


@dataclass
class HistoricalBundle:
    licenses: pd.DataFrame
    training: pd.DataFrame
    procedures: pd.DataFrame
    diagnosis: pd.DataFrame
    tasks: pd.DataFrame
    risk_reviews: pd.DataFrame
    credentialing: pd.DataFrame
    presents: pd.DataFrame
    orders: pd.DataFrame
    job_responses: pd.DataFrame
    sf_tasks: pd.DataFrame = field(default_factory=pd.DataFrame)
    provider_context: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_timings: dict[str, float] = field(default_factory=dict)
    source_row_counts: dict[str, int] = field(default_factory=dict)


class InferenceRepository:
    def __init__(self, connection, settings: Settings) -> None:
        self.connection = connection
        self.settings = settings

    def check_table_readability(self, table_name: str) -> tuple[bool, str | None]:
        if not self.table_exists(table_name):
            return False, "missing"
        try:
            fetch_dataframe(self.connection, f"SELECT TOP 0 * FROM {table_name}")
        except Exception as error:
            return False, str(error)
        return True, None

    def check_table_insertable(self, table_name: str) -> tuple[bool, str | None]:
        try:
            result = fetch_dataframe(
                self.connection,
                "SELECT HAS_PERMS_BY_NAME(?, 'OBJECT', 'INSERT') AS CanInsert",
                [table_name],
            )
            allowed = bool(int(result.iloc[0]["CanInsert"])) if not result.empty else False
            return (True, None) if allowed else (False, "INSERT permission denied")
        except Exception as error:
            return False, str(error)

    def check_table_updatable(self, table_name: str) -> tuple[bool, str | None]:
        try:
            result = fetch_dataframe(
                self.connection,
                "SELECT HAS_PERMS_BY_NAME(?, 'OBJECT', 'UPDATE') AS CanUpdate",
                [table_name],
            )
            allowed = bool(int(result.iloc[0]["CanUpdate"])) if not result.empty else False
            return (True, None) if allowed else (False, "UPDATE permission denied")
        except Exception as error:
            return False, str(error)

    def validate_ready_tables(self) -> dict[str, list[dict]]:
        results = {"source": [], "mapping": [], "output": []}
        for category, table_names in (
            ("source", self.settings.source_tables),
            ("mapping", self.settings.mapping_tables if self.settings.mapping_mode == "sql" else []),
            ("output", self.settings.output_tables if self.settings.require_output_tables else []),
        ):
            for table_name in table_names:
                readable, reason = self.check_table_readability(table_name)
                if not readable:
                    # Optional history sources (for example Salesforce Task)
                    # are allowed to be absent; their features use the
                    # contract-defined null/zero behavior. Required sources
                    # and every configured output table still fail readiness.
                    if category == "source" and table_name in self.settings.optional_source_tables and reason == "missing":
                        continue
                    results[category].append({"table": table_name, "reason": reason})
                elif category == "output":
                    writable, write_reason = self.check_table_insertable(table_name)
                    if not writable:
                        results[category].append({"table": table_name, "reason": write_reason})
                    else:
                        updatable, update_reason = self.check_table_updatable(table_name)
                        if not updatable:
                            results[category].append({"table": table_name, "reason": update_reason})
        return results

    def table_exists(self, table_name: str) -> bool:
        if table_name in _TABLE_EXISTS_CACHE:
            return _TABLE_EXISTS_CACHE[table_name]
        try:
            fetch_dataframe(self.connection, f"SELECT TOP 0 * FROM {table_name}")
        except Exception:
            _TABLE_EXISTS_CACHE[table_name] = False
            return False
        _TABLE_EXISTS_CACHE[table_name] = True
        return True

    @classmethod
    def from_settings(cls, settings: Settings):
        from app.db import connect

        return cls(connect(settings), settings)

    def _optional_columns(self, table_name: str, *column_names: str, prefix: str = "") -> dict[str, str]:
        available_names = self._table_columns(table_name)
        return {name: f"{prefix}{name}" if name in available_names else "NULL" for name in column_names}

    def _resolved_columns(self, table_name: str, candidates: dict[str, tuple[str, ...]]) -> dict[str, str]:
        """Resolve the first available physical column for each logical name."""
        available = self._table_columns(table_name)
        resolved: dict[str, str] = {}
        for logical_name, names in candidates.items():
            physical = next((name for name in names if name in available), None)
            resolved[logical_name] = f"[{physical}]" if physical else "NULL"
        return resolved

    def _table_columns(self, table_name: str) -> set[str]:
        """Return cached column metadata for a configured table."""
        cached = _TABLE_COLUMNS_CACHE.get(table_name)
        if cached is not None:
            return cached
        sql = """
        SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = PARSENAME(?, 2) AND TABLE_NAME = PARSENAME(?, 1)
        """
        try:
            columns = set(fetch_dataframe(self.connection, sql, [table_name, table_name])["COLUMN_NAME"])
        except Exception:
            columns = set()
        _TABLE_COLUMNS_CACHE[table_name] = columns
        return columns

    def load_order(self, order_id: str) -> pd.DataFrame:
        columns = self._optional_columns(
            self.settings.order_table,
            "Shipping_State__c",
            "Start__c",
            "End__c",
            "Daily_Rate__c",
            "Secondary_Specialty__c",
            "Board_Certification_Required__c",
            prefix="o.",
        )
        sql = f"""
        SELECT TOP 1
            CAST(o.SalesforceId AS nvarchar(64)) AS OrderSalesforceId,
            o.CreatedDate AS EntryDate,
            o.AssignmentType AS order_Assignment_Type__c,
            o.ShiftType AS order_Shift_Type__c,
            o.LocationType AS order_Location_Type__c,
            CAST({columns['Shipping_State__c']} AS nvarchar(255)) AS order_Shipping_State__c,
            COALESCE(CAST({columns['Shipping_State__c']} AS nvarchar(255)), a.WorkState) AS order_account_ShippingState,
            {columns['Start__c']} AS order_Start__c,
            {columns['End__c']} AS order_End__c,
            TRY_CAST({columns['Daily_Rate__c']} AS float) AS order_Daily_Rate__c,
            o.Specialty AS order_Specialty__c,
            CAST({columns['Secondary_Specialty__c']} AS nvarchar(255)) AS order_Secondary_Specialty__c,
            CAST({columns['Board_Certification_Required__c']} AS nvarchar(255)) AS order_Board_Certification_Required__c,
            a.WorkLatitude AS order_account_ShippingLatitude,
            a.WorkLongitude AS order_account_ShippingLongitude,
            o.ProviderLevel AS order_Provider_Level__c,
            o.TitleNew AS order_Provider_Title__c
        FROM {self.settings.order_table} o
        LEFT JOIN {self.settings.account_table} a ON a.SalesforceId = o.PrimaryWorkLocationId
        WHERE o.SalesforceId = ?
        """
        return fetch_dataframe(self.connection, sql, [order_id])

    def load_clinicians(self, provider_id: str | None = None) -> pd.DataFrame:
        columns = self._optional_columns(
            self.settings.contact_table,
            "Record_Type_Name__c",
            "RecordTypeName",
            "Has_Death_Certificate__c",
            "LicensedStates",
            "NPI_Number__c",
            "Has_Had_LOQ__c",
        )
        record_type_column = columns["Record_Type_Name__c"] if columns["Record_Type_Name__c"] != "NULL" else columns["RecordTypeName"]
        where_clause = "WHERE SalesforceId = ?" if provider_id else ""
        sql = f"""
        SELECT
            CAST(SalesforceId AS nvarchar(64)) AS ProviderSalesforceId,
            CAST(COALESCE({record_type_column}, 'provider') AS nvarchar(32)) AS RecordTypeName,
            CAST(0 AS bit) AS IsDeleted,
            ProviderStatus AS ProviderStatus,
            PreferenceStatus AS PreferenceStatus,
            Status AS ContactStatus,
            DoNotCall AS DoNotCall,
            CAST(COALESCE({columns['Has_Death_Certificate__c']}, 0) AS bit) AS HasDeathCertificate,
            HomePhone AS HomePhone,
            MobilePhone AS MobilePhone,
            Email AS Email,
            AssignmentType AS clin_Assignment_Type__c,
            ShiftType AS clin_Shift_Type__c,
            LocationType AS clin_Location_Type__c,
            LocumsOnly AS clin_Locums_Only__c,
            GeographicPreferences AS clin_Geographic_Preferences__c,
            COALESCE(ActiveLicenseStates, {columns['LicensedStates']}) AS clin_Licensed_States__c,
            CVReceivedDate AS clin_CV_Received_Date__c,
            COALESCE({columns['NPI_Number__c']}, ProviderExternalId) AS clin_NPI_Number__c,
            BoardCertifiedSpecialties AS clin_Board_Certified_Specialties__c,
            CAST({columns['Has_Had_LOQ__c']} AS nvarchar(255)) AS clin_Has_Had_LOQ__c,
            MailingLatitude AS clin_MailingLatitude,
            MailingLongitude AS clin_MailingLongitude,
            ProviderLevel AS clin_Provider_Level__c,
            ProviderTitle AS clin_Provider_Title__c
        FROM {self.settings.contact_table}
        {where_clause}
        """
        return fetch_dataframe(self.connection, sql, [provider_id] if provider_id else None)

    def load_clinician(self, provider_id: str) -> pd.DataFrame:
        """Load one clinician using the explicit clinician projection."""
        return self.load_clinicians(provider_id=str(provider_id))

    def load_provider_orders(self, provider_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Load the eligible order pool for Provider -> Order matching.

        The order-level proposal keeps orders with OpenOrderRevenue > 1 or
        ProbabilitytoFill = 0, and requires a valid primary work location.
        Provider-specific level/title/specialty filtering is applied after
        this projection.
        """
        columns = self._resolved_columns(
            self.settings.order_table,
            {
                "shipping_state": ("Shipping_State__c", "ShippingState", "ShippingState__c"),
                "start_date": ("StartDate", "Start__c", "Start_Date__c"),
                "end_date": ("EndDate", "End__c", "End_Date__c"),
                "daily_rate": ("DailyRate", "Daily_Rate__c", "DailyRate__c"),
                "secondary_specialty": ("Secondary_Specialty__c", "SecondarySpecialty"),
                "board_required": ("Board_Certification_Required__c", "BoardCertificationRequired"),
                "open_revenue": ("OpenOrderRevenue", "Open_Order_Revenue__c"),
                "fill_probability": ("ProbabilitytoFill", "Probability_to_Fill__c"),
                "primary_work_location": ("PrimaryWorkLocationId", "Primary_Work_Location__c"),
            },
        )
        required = ("open_revenue", "fill_probability", "primary_work_location")
        if any(columns[name] == "NULL" for name in required):
            raise ValueError("Order table is missing required reverse-match columns: " + ", ".join(required))
        sql = f"""
        SELECT
            CAST(o.SalesforceId AS nvarchar(64)) AS OrderSalesforceId,
            o.CreatedDate AS EntryDate,
            o.AssignmentType AS order_Assignment_Type__c,
            o.ShiftType AS order_Shift_Type__c,
            o.LocationType AS order_Location_Type__c,
            CAST({columns['shipping_state']} AS nvarchar(255)) AS order_Shipping_State__c,
            COALESCE(CAST({columns['shipping_state']} AS nvarchar(255)), a.WorkState) AS order_account_ShippingState,
            {columns['start_date']} AS order_Start__c,
            {columns['end_date']} AS order_End__c,
            TRY_CAST({columns['daily_rate']} AS float) AS order_Daily_Rate__c,
            o.Specialty AS order_Specialty__c,
            CAST({columns['secondary_specialty']} AS nvarchar(255)) AS order_Secondary_Specialty__c,
            CAST({columns['board_required']} AS nvarchar(255)) AS order_Board_Certification_Required__c,
            a.WorkLatitude AS order_account_ShippingLatitude,
            a.WorkLongitude AS order_account_ShippingLongitude,
            o.ProviderLevel AS order_Provider_Level__c,
            o.TitleNew AS order_Provider_Title__c,
            TRY_CAST({columns['open_revenue']} AS float) AS OpenOrderRevenue,
            TRY_CAST({columns['fill_probability']} AS float) AS ProbabilitytoFill,
            {columns['primary_work_location']} AS PrimaryWorkLocationId,
            {columns['end_date']} AS EndDate
        FROM {self.settings.order_table} o
        JOIN {self.settings.account_table} a
          ON {columns['primary_work_location']} = a.SalesforceId
        WHERE TRY_CAST({columns['open_revenue']} AS float) > 1
           OR TRY_CAST({columns['fill_probability']} AS float) = 0
        """
        return fetch_dataframe(self.connection, sql)

    @staticmethod
    def _empty_clinician_frame() -> pd.DataFrame:
        """Return the clinician projection without querying the database."""
        return pd.DataFrame(columns=[
            "ProviderSalesforceId", "RecordTypeName", "IsDeleted",
            "ProviderStatus", "PreferenceStatus", "ContactStatus",
            "DoNotCall", "HasDeathCertificate", "HomePhone", "MobilePhone",
            "Email", "clin_Assignment_Type__c", "clin_Shift_Type__c",
            "clin_Location_Type__c", "clin_Locums_Only__c",
            "clin_Geographic_Preferences__c", "clin_Licensed_States__c",
            "clin_CV_Received_Date__c", "clin_NPI_Number__c",
            "clin_Board_Certified_Specialties__c", "clin_Has_Had_LOQ__c",
            "clin_MailingLatitude", "clin_MailingLongitude",
            "clin_Provider_Level__c", "clin_Provider_Title__c",
            "specialty_match_tier",
        ])

    def load_filtered_clinicians(self, order_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Load only clinicians that can pass the request's hard filters.

        The specialty relationship is applied in SQL so the API does not transfer
        every clinician and provider-specialty row before filtering them in Python.
        The existing Python filters still run as a defensive compatibility check.
        """
        if self.settings.use_provider_snapshot and self.settings.provider_snapshot_table:
            return self.load_filtered_clinicians_from_snapshot(order_df, threshold)

        order = order_df.iloc[0]
        level = str(order.get("order_Provider_Level__c") or "").strip().lower()
        title = str(order.get("order_Provider_Title__c") or "").strip().lower()
        level_tokens = direct_tokens(level)
        title_tokens = direct_tokens(title)
        specialty_tokens = sorted(direct_tokens(order.get("order_Specialty__c")))

        role_groups = {
            "physician": {"md", "do", "physician", "doctor"},
            "advanced_practice": {"np", "pa", "crna", "advanced practitioner", "advanced practice"},
        }
        level_values = sorted(next((values for values in role_groups.values() if level_tokens & values), level_tokens))
        title_groups = {
            "physician": {"md", "do"},
            "advanced_practice": {"np", "pa", "crna"},
        }
        title_values = sorted(next((values for values in title_groups.values() if title_tokens & values), title_tokens))
        if not level_values or not title_values or not specialty_tokens:
            return self._empty_clinician_frame()

        columns = self._optional_columns(
            self.settings.contact_table,
            "Record_Type_Name__c",
            "RecordTypeName",
            "Has_Death_Certificate__c",
            "LicensedStates",
            "NPI_Number__c",
            "Has_Had_LOQ__c",
        )
        record_type_column = columns["Record_Type_Name__c"] if columns["Record_Type_Name__c"] != "NULL" else columns["RecordTypeName"]
        has_crosswalk = self.table_exists(self.settings.specialty_crosswalk_table)
        if not has_crosswalk:
            return self._empty_clinician_frame()
        def token_match_sql(column: str, values: list[str]) -> tuple[str, list[str]]:
            normalized = f"'|' + REPLACE(REPLACE(REPLACE(REPLACE(LOWER(LTRIM(RTRIM(CAST({column} AS nvarchar(255))))), ';', '|'), ',', '|'), '/', '|'), ' ', '|') + '|'"
            patterns = [f"%|{value.replace(' ', '|')}|%" for value in values]
            return "(" + " OR ".join(f"{normalized} LIKE ?" for _ in patterns) + ")", patterns

        level_match, level_params = token_match_sql("c.ProviderLevel", level_values)
        title_match, title_params = token_match_sql("c.ProviderTitle", title_values)
        params: list[object] = [float(threshold), json.dumps(specialty_tokens)] + level_params + title_params
        sql = f"""
        WITH SpecialtyMatches AS
        (
            SELECT
                ps.ProviderSalesforceId AS ProviderSalesforceId,
                MAX(TRY_CAST(cw.specialty_match_tier AS float)) AS specialty_match_tier
            FROM {self.settings.provider_specialty_table} ps
            JOIN {self.settings.specialty_crosswalk_table} cw
              ON LOWER(LTRIM(RTRIM(CAST(cw.clinician_specialty_norm AS nvarchar(255))))) = LOWER(LTRIM(RTRIM(CAST(ps.Specialty AS nvarchar(255)))))
             AND cw.is_active = 1
             AND TRY_CAST(cw.specialty_match_tier AS float) >= ?
            WHERE LOWER(LTRIM(RTRIM(CAST(cw.order_specialty_norm AS nvarchar(255))))) IN (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max))))
              AND (NULLIF(LTRIM(RTRIM(CAST(ps.ProviderPreference AS nvarchar(64)))), '') IS NULL OR LOWER(LTRIM(RTRIM(CAST(ps.ProviderPreference AS nvarchar(64))))) = 'practicing')
            GROUP BY ps.ProviderSalesforceId
        ),
        EligibleProviders AS
        (
            SELECT
                c.SalesforceId,
                c.ProviderStatus,
                c.PreferenceStatus,
                c.Status,
                c.DoNotCall,
                c.HomePhone,
                c.MobilePhone,
                c.Email,
                c.AssignmentType,
                c.ShiftType,
                c.LocationType,
                c.LocumsOnly,
                c.GeographicPreferences,
                c.ActiveLicenseStates,
                c.CVReceivedDate,
                c.ProviderExternalId,
                c.BoardCertifiedSpecialties,
                c.MailingLatitude,
                c.MailingLongitude,
                c.ProviderLevel,
                c.ProviderTitle,
                {record_type_column} AS [Record_Type_Name__c],
                {columns['Has_Death_Certificate__c']} AS [Has_Death_Certificate__c],
                {columns['LicensedStates']} AS [LicensedStates],
                {columns['NPI_Number__c']} AS [NPI_Number__c],
                {columns['Has_Had_LOQ__c']} AS [Has_Had_LOQ__c]
            FROM {self.settings.contact_table} c
            WHERE LOWER(LTRIM(RTRIM(COALESCE(CAST({record_type_column} AS nvarchar(32)), 'provider')))) = 'provider'
              AND LOWER(LTRIM(RTRIM(COALESCE(CAST(c.ProviderStatus AS nvarchar(64)), '')))) = 'active'
              AND LOWER(LTRIM(RTRIM(COALESCE(CAST(c.PreferenceStatus AS nvarchar(64)), '')))) NOT IN ('not qualified', 'not interested')
              AND LOWER(LTRIM(RTRIM(COALESCE(CAST(c.Status AS nvarchar(64)), '')))) NOT IN ('deceased', 'do not contact')
              AND LOWER(LTRIM(RTRIM(COALESCE(CAST(c.DoNotCall AS nvarchar(16)), '')))) NOT IN ('true', '1', 'yes', 'y')
              AND LOWER(LTRIM(RTRIM(COALESCE(CAST({columns['Has_Death_Certificate__c']} AS nvarchar(16)), '')))) NOT IN ('true', '1', 'yes', 'y')
              AND (NULLIF(LTRIM(RTRIM(CAST(c.HomePhone AS nvarchar(255)))), '') IS NOT NULL OR NULLIF(LTRIM(RTRIM(CAST(c.MobilePhone AS nvarchar(255)))), '') IS NOT NULL OR NULLIF(LTRIM(RTRIM(CAST(c.Email AS nvarchar(255)))), '') IS NOT NULL)
              AND {level_match}
              AND {title_match}
        )
        SELECT
            c.SalesforceId AS ProviderSalesforceId,
            CAST(COALESCE(c.[Record_Type_Name__c], 'provider') AS nvarchar(32)) AS RecordTypeName,
            CAST(0 AS bit) AS IsDeleted,
            c.ProviderStatus AS ProviderStatus,
            c.PreferenceStatus AS PreferenceStatus,
            c.Status AS ContactStatus,
            c.DoNotCall AS DoNotCall,
            CAST(COALESCE(c.[Has_Death_Certificate__c], 0) AS bit) AS HasDeathCertificate,
            c.HomePhone AS HomePhone,
            c.MobilePhone AS MobilePhone,
            c.Email AS Email,
            c.AssignmentType AS clin_Assignment_Type__c,
            c.ShiftType AS clin_Shift_Type__c,
            c.LocationType AS clin_Location_Type__c,
            c.LocumsOnly AS clin_Locums_Only__c,
            c.GeographicPreferences AS clin_Geographic_Preferences__c,
            COALESCE(c.ActiveLicenseStates, c.[LicensedStates]) AS clin_Licensed_States__c,
            c.CVReceivedDate AS clin_CV_Received_Date__c,
            COALESCE(c.[NPI_Number__c], c.ProviderExternalId) AS clin_NPI_Number__c,
            c.BoardCertifiedSpecialties AS clin_Board_Certified_Specialties__c,
            CAST(c.[Has_Had_LOQ__c] AS nvarchar(255)) AS clin_Has_Had_LOQ__c,
            c.MailingLatitude AS clin_MailingLatitude,
            c.MailingLongitude AS clin_MailingLongitude,
            c.ProviderLevel AS clin_Provider_Level__c,
            c.ProviderTitle AS clin_Provider_Title__c,
            sm.specialty_match_tier AS specialty_match_tier
        FROM EligibleProviders c
        JOIN SpecialtyMatches sm
          ON sm.ProviderSalesforceId = c.SalesforceId
        OPTION (RECOMPILE)
        """
        return fetch_dataframe(self.connection, sql, params)

    def load_filtered_clinicians_from_snapshot(self, order_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
        """Load order-compatible providers from the refreshed provider snapshot."""
        order = order_df.iloc[0]
        level_tokens = direct_tokens(str(order.get("order_Provider_Level__c") or "").strip().lower())
        title_tokens = direct_tokens(str(order.get("order_Provider_Title__c") or "").strip().lower())
        specialty_tokens = sorted(direct_tokens(order.get("order_Specialty__c")))
        role_groups = {
            "physician": {"md", "do", "physician", "doctor"},
            "advanced_practice": {"np", "pa", "crna", "advanced practitioner", "advanced practice"},
        }
        level_values = sorted(next((values for values in role_groups.values() if level_tokens & values), level_tokens))
        title_groups = {"physician": {"md", "do"}, "advanced_practice": {"np", "pa", "crna"}}
        title_values = sorted(next((values for values in title_groups.values() if title_tokens & values), title_tokens))
        if not level_values or not title_values or not specialty_tokens:
            return self._empty_clinician_frame()

        def token_match_sql(column: str, values: list[str]) -> tuple[str, list[str]]:
            normalized = f"'|' + REPLACE(REPLACE(REPLACE(REPLACE(LOWER(LTRIM(RTRIM(CAST({column} AS nvarchar(255))))), ';', '|'), ',', '|'), '/', '|'), ' ', '|') + '|'"
            patterns = [f"%|{value.replace(' ', '|')}|%" for value in values]
            return "(" + " OR ".join(f"{normalized} LIKE ?" for _ in patterns) + ")", patterns

        level_match, level_params = token_match_sql("c.ProviderLevel", level_values)
        title_match, title_params = token_match_sql("c.ProviderTitle", title_values)
        params: list[object] = [float(threshold), json.dumps(specialty_tokens)] + level_params + title_params
        table = self.settings.provider_snapshot_table
        sql = f"""
        WITH SpecialtyMatches AS
        (
            SELECT ps.ProviderSalesforceId,
                   MAX(TRY_CAST(cw.specialty_match_tier AS float)) AS specialty_match_tier
            FROM {self.settings.provider_specialty_table} ps
            JOIN {self.settings.specialty_crosswalk_table} cw
              ON LOWER(LTRIM(RTRIM(CAST(cw.clinician_specialty_norm AS nvarchar(255))))) = LOWER(LTRIM(RTRIM(CAST(ps.Specialty AS nvarchar(255)))))
             AND cw.is_active = 1
             AND TRY_CAST(cw.specialty_match_tier AS float) >= ?
            WHERE LOWER(LTRIM(RTRIM(CAST(cw.order_specialty_norm AS nvarchar(255))))) IN
                (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max))))
              AND (NULLIF(LTRIM(RTRIM(CAST(ps.ProviderPreference AS nvarchar(64)))), '') IS NULL
                   OR LOWER(LTRIM(RTRIM(CAST(ps.ProviderPreference AS nvarchar(64))))) = 'practicing')
            GROUP BY ps.ProviderSalesforceId
        )
        SELECT
            c.ProviderSalesforceId,
            CAST(c.RecordTypeName AS nvarchar(32)) AS RecordTypeName,
            c.IsDeleted,
            c.ProviderStatus,
            c.PreferenceStatus,
            c.ContactStatus,
            c.DoNotCall,
            CAST(COALESCE(c.HasDeathCertificate, 0) AS bit) AS HasDeathCertificate,
            c.HomePhone,
            c.MobilePhone,
            c.Email,
            c.AssignmentType AS clin_Assignment_Type__c,
            c.ShiftType AS clin_Shift_Type__c,
            c.LocationType AS clin_Location_Type__c,
            c.LocumsOnly AS clin_Locums_Only__c,
            c.GeographicPreferences AS clin_Geographic_Preferences__c,
            c.LicensedStates AS clin_Licensed_States__c,
            c.CVReceivedDate AS clin_CV_Received_Date__c,
            c.NPI_Number AS clin_NPI_Number__c,
            c.BoardCertifiedSpecialties AS clin_Board_Certified_Specialties__c,
            c.HasHadLOQ AS clin_Has_Had_LOQ__c,
            c.MailingLatitude AS clin_MailingLatitude,
            c.MailingLongitude AS clin_MailingLongitude,
            c.ProviderLevel AS clin_Provider_Level__c,
            c.ProviderTitle AS clin_Provider_Title__c,
            sm.specialty_match_tier
        FROM {table} c
        JOIN SpecialtyMatches sm ON sm.ProviderSalesforceId = c.ProviderSalesforceId
        WHERE LOWER(LTRIM(RTRIM(COALESCE(c.RecordTypeName, 'provider')))) = 'provider'
          AND LOWER(LTRIM(RTRIM(COALESCE(c.ProviderStatus, '')))) = 'active'
          AND LOWER(LTRIM(RTRIM(COALESCE(c.PreferenceStatus, '')))) NOT IN ('not qualified', 'not interested')
          AND LOWER(LTRIM(RTRIM(COALESCE(c.ContactStatus, '')))) NOT IN ('deceased', 'do not contact')
          AND LOWER(LTRIM(RTRIM(COALESCE(c.DoNotCall, '')))) NOT IN ('true', '1', 'yes', 'y')
          AND LOWER(LTRIM(RTRIM(COALESCE(c.HasDeathCertificate, '')))) NOT IN ('true', '1', 'yes', 'y')
          AND (NULLIF(LTRIM(RTRIM(c.HomePhone)), '') IS NOT NULL
               OR NULLIF(LTRIM(RTRIM(c.MobilePhone)), '') IS NOT NULL
               OR NULLIF(LTRIM(RTRIM(c.Email)), '') IS NOT NULL)
          AND {level_match}
          AND {title_match}
        OPTION (RECOMPILE)
        """
        return fetch_dataframe(self.connection, sql, params)

    def load_provider_specialties(self, provider_ids: list[str]) -> pd.DataFrame:
        if not provider_ids:
            return pd.DataFrame(columns=["ProviderSalesforceId", "Specialty__c", "Provider_Preference__c"])
        sql = f"""
        SELECT ProviderSalesforceId AS ProviderSalesforceId,
               Specialty AS Specialty__c, ProviderPreference AS Provider_Preference__c
        FROM {self.settings.provider_specialty_table}
        WHERE ProviderSalesforceId IN (
            SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max)))
        )
        """
        return fetch_dataframe(self.connection, sql, [json.dumps(provider_ids)])

    def load_specialty_crosswalk(self) -> pd.DataFrame:
        if not self.table_exists(self.settings.specialty_crosswalk_table):
            return pd.DataFrame(columns=["order_specialty_norm", "clinician_specialty_norm", "specialty_match_tier", "mapping_version", "is_active"])
        sql = f"SELECT order_specialty_norm, clinician_specialty_norm, specialty_match_tier, mapping_version, is_active FROM {self.settings.specialty_crosswalk_table} WHERE is_active = 1"
        return fetch_dataframe(self.connection, sql)

    def load_mapping_table(self, table_name: str) -> pd.DataFrame:
        cache_key = (self.settings.sql_server, self.settings.sql_database, table_name)
        ttl = max(0, int(self.settings.mapping_cache_ttl_seconds))
        now = monotonic()
        if ttl:
            with _MAPPING_CACHE_LOCK:
                cached = _MAPPING_CACHE.get(cache_key)
            if cached and now - cached[0] < ttl:
                logger.debug("mapping_cache_hit table=%s age_seconds=%.3f", table_name, now - cached[0])
                return cached[1].copy(deep=True)

        sql = f"SELECT order_token, clinician_token, relation FROM {table_name}"
        frame = fetch_dataframe(self.connection, sql)
        if ttl:
            with _MAPPING_CACHE_LOCK:
                _MAPPING_CACHE[cache_key] = (monotonic(), frame.copy(deep=True))
        logger.debug("mapping_cache_refresh table=%s rows=%d", table_name, len(frame))
        return frame.copy(deep=True)

    def load_historical_bundle(
        self,
        provider_ids: list[str],
        npis: list[str],
        order_date=None,
        order_id: str | None = None,
    ) -> HistoricalBundle:
        # These sources are independent. Use separate connections so one slow
        # table does not block every other history query on the request's
        # single connection.
        source_timings: dict[str, float] = {}
        source_row_counts: dict[str, int] = {}

        def load_one(kind: str) -> pd.DataFrame:
            started = perf_counter()
            frame = pd.DataFrame()
            logger.info("historical_source_start source=%s", kind)
            repository = InferenceRepository.from_settings(self.settings)
            try:
                if kind in {"risk_context", "credential_context", "backdoor_context", "task_context"}:
                    if not provider_ids:
                        return pd.DataFrame()
                    order_date_value = order_date if order_date is not None else pd.Timestamp.utcnow()
                    provider_json = json.dumps(provider_ids)
                    queries = {
                        "risk_context": (
                            repository.settings.risk_review_table,
                            "SELECT ProviderSalesforceId, RiskDecision, EndDate FROM {table} WHERE EndDate IS NOT NULL AND EndDate < ? AND ProviderSalesforceId IN (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max))))",
                            [order_date_value, provider_json],
                        ),
                        "credential_context": (
                            repository.settings.credentialing_table,
                            "SELECT ProviderSalesforceId, ApprovedUntil, CredentialingStatus FROM {table} WHERE ProviderSalesforceId IN (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max))))",
                            [provider_json],
                        ),
                        "backdoor_context": (
                            repository.settings.tasks_table,
                            "SELECT DISTINCT WhoId AS ProviderSalesforceId FROM {table} WHERE CreatedDate >= DATEADD(month, -?, ?) AND CreatedDate < ? AND BackdoorNotes IS NOT NULL AND WhoId IN (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max))))",
                            [int(repository.settings.lookback_months), order_date_value, order_date_value, provider_json],
                        ),
                        "task_context": (
                            repository.settings.sf_tasks_table,
                            "SELECT WhoId AS ProviderSalesforceId, COUNT(*) AS sf_task_count_12m FROM {table} WHERE CreatedDate >= DATEADD(month, -12, ?) AND CreatedDate < ? AND WhoId IN (SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max)))) GROUP BY WhoId",
                            [order_date_value, order_date_value, provider_json],
                        ),
                    }
                    table_name, query_template, params = queries[kind]
                    if not repository.table_exists(table_name):
                        return pd.DataFrame()
                    frame = fetch_dataframe(repository.connection, query_template.format(table=table_name), params)
                    return frame
                if kind == "procedures":
                    if not npis or not repository.table_exists(repository.settings.procedures_table):
                        return pd.DataFrame(columns=["npi", "procedure_count_12m"])
                    columns = repository._resolved_columns(
                        repository.settings.procedures_table,
                        {
                            "npi": ("npi", "NPI", "Npi"),
                            "last_claim_date": ("last_claim_date", "LastClaimDate", "ClaimDate"),
                            "procedure_code": ("procedure_code", "ProcedureCode", "Code"),
                        },
                    )
                    if any(columns[name] == "NULL" for name in ("npi", "last_claim_date", "procedure_code")):
                        return pd.DataFrame(columns=["npi", "procedure_count_12m"])
                    cutoff = order_date if order_date is not None else pd.Timestamp.utcnow()
                    sql = f"""
                    SELECT {columns['npi']} AS npi,
                           COUNT(DISTINCT {columns['procedure_code']}) AS procedure_count_12m
                    FROM {repository.settings.procedures_table}
                    WHERE {columns['last_claim_date']} >= DATEADD(month, -12, ?)
                      AND {columns['last_claim_date']} < ?
                      AND {columns['npi']} IN (
                          SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max)))
                      )
                    GROUP BY {columns['npi']}
                    """
                    return fetch_dataframe(repository.connection, sql, [cutoff, cutoff, json.dumps(npis)])
                if kind == "job_responses" and order_id:
                    if not provider_ids or not repository.table_exists(repository.settings.job_response_table):
                        return pd.DataFrame(columns=["ProviderSalesforceId", "DateofResponse", "OrderSalesforceId"])
                    columns = repository._resolved_columns(
                        repository.settings.job_response_table,
                        {
                            "provider": ("ProviderSalesforceId",),
                            "response_date": ("DateofResponse", "ResponseDate", "CreatedDate"),
                            "order": ("OrderSalesforceId", "OrderId"),
                        },
                    )
                    if any(columns[name] == "NULL" for name in ("provider", "response_date", "order")):
                        # Preserve compatibility with mirrors that use a
                        # different JobResponse schema.
                        pass
                    else:
                        cutoff = order_date if order_date is not None else pd.Timestamp.utcnow()
                        inclusive = "<=" if self.settings.job_response_inclusive else "<"
                        sql = f"""
                        SELECT {columns['provider']} AS ProviderSalesforceId,
                               MAX({columns['response_date']}) AS DateofResponse,
                               ? AS OrderSalesforceId
                        FROM {repository.settings.job_response_table}
                        WHERE {columns['response_date']} IS NOT NULL
                          AND {columns['response_date']} {inclusive} ?
                          AND {columns['order']} = ?
                          AND {columns['provider']} IN (
                              SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max)))
                          )
                        GROUP BY {columns['provider']}
                        """
                        return fetch_dataframe(
                            repository.connection,
                            sql,
                            [order_id, cutoff, order_id, json.dumps(provider_ids)],
                        )
                table, key, values, optional = {
                    "licenses": (repository.settings.licenses_table, ["npi"], npis, True),
                    "training": (repository.settings.training_table, ["npi"], npis, True),
                    "procedures": (repository.settings.procedures_table, ["npi"], npis, True),
                    "presents": (repository.settings.presents_table, ["ProviderSalesforceId"], provider_ids, False),
                    "job_responses": (repository.settings.job_response_table, ["ProviderSalesforceId"], provider_ids, False),
                }[kind]
                frame = repository._load_for_column(table, key, values, optional=optional, source_kind=kind)
                return frame
            finally:
                elapsed = perf_counter() - started
                source_timings[kind] = elapsed
                source_row_counts[kind] = len(frame)
                logger.info(
                    "historical_source_complete source=%s elapsed_seconds=%.3f rows=%d",
                    kind,
                    elapsed,
                    len(frame),
                )
                logger.info(
                    "historical_source_complete source=%s elapsed_seconds=%.3f rows=%d",
                    kind,
                    elapsed,
                    len(frame),
                )
                repository.close()

        # Orders depend on qualifying Present rows.  Load the independent
        # sources first, then issue a targeted Order query using distinct
        # PresentOrderId values instead of scanning dbo.[Order].
        kinds = [
            "licenses", "training", "procedures", "presents", "job_responses",
            "risk_context", "credential_context", "backdoor_context", "task_context",
        ]
        workers = max(1, min(int(self.settings.historical_query_workers), len(kinds)))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="history-load") as executor:
            frames = dict(zip(kinds, executor.map(load_one, kinds)))
        context = pd.DataFrame({"ProviderSalesforceId": [str(value) for value in provider_ids]})
        context = context.drop_duplicates("ProviderSalesforceId").set_index("ProviderSalesforceId")
        risk = frames.get("risk_context", pd.DataFrame()).copy()
        if not risk.empty:
            risk["EndDate"] = pd.to_datetime(risk.get("EndDate"), errors="coerce")
            risk = risk.sort_values(["ProviderSalesforceId", "EndDate"], ascending=[True, False]).drop_duplicates("ProviderSalesforceId")
            context = context.join(risk.set_index("ProviderSalesforceId")[["RiskDecision"]], how="left")
        credentials = frames.get("credential_context", pd.DataFrame()).copy()
        if not credentials.empty:
            credentials["ApprovedUntil"] = pd.to_datetime(credentials.get("ApprovedUntil"), errors="coerce")
            credentials = credentials.sort_values(["ProviderSalesforceId", "ApprovedUntil"], ascending=[True, False]).drop_duplicates("ProviderSalesforceId")
            context = context.join(
                credentials.set_index("ProviderSalesforceId")[["ApprovedUntil", "CredentialingStatus"]],
                how="left",
            )
        backdoor = frames.get("backdoor_context", pd.DataFrame())
        if not backdoor.empty:
            backdoor = backdoor[["ProviderSalesforceId"]].drop_duplicates().assign(backdoor_recent=1.0)
            context = context.join(backdoor.set_index("ProviderSalesforceId")[["backdoor_recent"]], how="left")
        tasks = frames.get("task_context", pd.DataFrame())
        if not tasks.empty:
            context = context.join(tasks.set_index("ProviderSalesforceId")[["sf_task_count_12m"]], how="left")
        context = context.reset_index()
        if "RiskDecision" not in context:
            context["RiskDecision"] = None
        if "ApprovedUntil" not in context:
            context["ApprovedUntil"] = pd.NaT
        if "CredentialingStatus" not in context:
            context["CredentialingStatus"] = None
        context["risk_decision"] = context["RiskDecision"].fillna("None")
        # SQL datetime values are timezone-naive, while pandas' UTC helpers
        # may produce timezone-aware timestamps. Normalize both sides before
        # comparing credential expiry dates.
        approved_until = pd.to_datetime(
            context.get("ApprovedUntil"), errors="coerce", utc=True
        ).dt.tz_localize(None)
        status = context.get("CredentialingStatus", pd.Series(index=context.index, dtype=object))
        cutoff = pd.to_datetime(order_date, errors="coerce", utc=True)
        if cutoff is None or pd.isna(cutoff):
            cutoff = pd.Timestamp.now(tz="UTC")
        cutoff = cutoff.tz_localize(None)
        context["cred_status"] = "Not Credentialed"
        context.loc[context["ProviderSalesforceId"].notna() & approved_until.isna() & status.isna(), "cred_status"] = "Missing"
        context.loc[approved_until.notna() & (approved_until > cutoff), "cred_status"] = "Credentialed"
        context.loc[approved_until.notna() & (approved_until <= cutoff), "cred_status"] = "Previously Credentialed"
        context.loc[status.isin(["App Sent", "App Requested", "In Process", "App Received"]), "cred_status"] = "In Process"
        if "backdoor_recent" not in context:
            context["backdoor_recent"] = 0.0
        if "sf_task_count_12m" not in context:
            context["sf_task_count_12m"] = 0
        context["backdoor_recent"] = context["backdoor_recent"].fillna(0.0)
        context["sf_task_count_12m"] = context["sf_task_count_12m"].fillna(0).astype(int)
        frames["provider_context"] = context[["ProviderSalesforceId", "risk_decision", "cred_status", "backdoor_recent", "sf_task_count_12m"]]
        source_timings["provider_context"] = max((source_timings.get(name, 0.0) for name in ("risk_context", "credential_context", "backdoor_context", "task_context")), default=0.0)
        source_row_counts["provider_context"] = len(context)
        for part_name in ("risk_context", "credential_context", "backdoor_context", "task_context"):
            frames.pop(part_name, None)

        order_started = perf_counter()
        frames["orders"] = self._load_historical_orders(frames.get("presents", pd.DataFrame()), order_date)
        source_timings["orders"] = perf_counter() - order_started
        source_row_counts["orders"] = len(frames["orders"])
        logger.info(
            "historical_source_complete source=orders elapsed_seconds=%.3f rows=%d",
            source_timings["orders"],
            len(frames["orders"]),
        )
        frames.setdefault("tasks", pd.DataFrame())
        frames.setdefault("diagnosis", pd.DataFrame())
        frames.setdefault("risk_reviews", pd.DataFrame())
        frames.setdefault("credentialing", pd.DataFrame())
        frames.setdefault("sf_tasks", pd.DataFrame())
        frames["source_timings"] = source_timings
        frames["source_row_counts"] = source_row_counts
        return HistoricalBundle(**frames)

    def load_provider_order_history(
        self,
        provider_id: str,
        order_ids: list[str],
        order_dates: list[object] | pd.Series,
        npi: str | None = None,
    ) -> HistoricalBundle:
        """Load one provider's history once for a batch of candidate orders.

        The source queries use the latest candidate order date as their upper
        bound and return provider/order event keys.  The feature builder then
        applies each candidate order's own cutoff and OrderSalesforceId.  This
        avoids issuing one historical query per candidate order.
        """
        if not order_ids:
            return HistoricalBundle(
                licenses=pd.DataFrame(), training=pd.DataFrame(), procedures=pd.DataFrame(),
                diagnosis=pd.DataFrame(), tasks=pd.DataFrame(), risk_reviews=pd.DataFrame(),
                credentialing=pd.DataFrame(), presents=pd.DataFrame(), orders=pd.DataFrame(),
                job_responses=pd.DataFrame(), sf_tasks=pd.DataFrame(), provider_context=pd.DataFrame(),
            )
        dates = pd.to_datetime(pd.Series(order_dates), errors="coerce", utc=True).dropna()
        cutoff = dates.max() if not dates.empty else pd.Timestamp.utcnow()
        return self.load_historical_bundle(
            [str(provider_id)],
            [str(npi)] if npi else [],
            order_date=cutoff,
            order_id=None,
        )

    def _load_historical_orders(self, presents: pd.DataFrame, order_date=None) -> pd.DataFrame:
        """Load only Orders referenced by qualifying historical Presents."""
        empty_columns = ["Id", "Specialty__c", "CreatedDate", "StartDate", "EndDate", "ShippingState", "Daily_Rate__c"]
        if presents is None or presents.empty:
            return pd.DataFrame(columns=empty_columns)

        present_order_col = next(
            (column for column in ("PresentOrderId", "OrderSalesforceId", "OrderId") if column in presents.columns),
            None,
        )
        if not present_order_col:
            return pd.DataFrame(columns=empty_columns)

        eligible = presents.copy()
        present_date_col = next((column for column in ("PresentDate", "CreatedDate") if column in eligible.columns), None)
        if order_date is not None and present_date_col:
            dates = pd.to_datetime(
                eligible[present_date_col], errors="coerce", utc=True
            ).dt.tz_localize(None)
            cutoff = pd.to_datetime(order_date, errors="coerce", utc=True)
            if cutoff is not None and not pd.isna(cutoff):
                cutoff = cutoff.tz_localize(None)
            eligible = eligible.loc[dates.notna() & (dates < cutoff)]

        order_ids = (
            eligible[present_order_col]
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda values: values.ne("")]
            .drop_duplicates()
            .tolist()
        )
        if not order_ids:
            return pd.DataFrame(columns=empty_columns)

        columns = self._resolved_columns(
            self.settings.order_table,
            {
                "StartDate": ("StartDate", "Start__c"),
                "EndDate": ("EndDate", "End__c"),
                "ShippingState": ("ShippingState", "Shipping_State__c"),
                "Daily_Rate__c": ("DailyRate", "Daily_Rate__c"),
            },
        )
        sql = f"""
        SELECT
            SalesforceId AS Id,
            Specialty AS Specialty__c,
            CreatedDate,
            {columns['StartDate']} AS StartDate,
            {columns['EndDate']} AS EndDate,
            {columns['ShippingState']} AS ShippingState,
            TRY_CAST({columns['Daily_Rate__c']} AS float) AS Daily_Rate__c
        FROM {self.settings.order_table}
        WHERE SalesforceId IN
        (
            SELECT [value]
            FROM OPENJSON(CAST(? AS nvarchar(max)))
        )
        """
        return fetch_dataframe(self.connection, sql, [json.dumps(order_ids)])

    def write_predictions(self, predictions_df: pd.DataFrame) -> None:
        sql = f"INSERT INTO {self.settings.predictions_table} (OrderSalesforceId, ProviderSalesforceId, InferenceRunId, model_probability, display_score, ProviderRank, model_version, feature_version, scored_at_utc, candidate_count, ExplanationStatus) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        rows = [
            (
                row.OrderSalesforceId,
                row.ProviderSalesforceId,
                row.InferenceRunId,
                float(row.PredictionScore),
                float(row.PredictionScore),
                int(row.ProviderRank),
                row.ModelVersion,
                getattr(row, "FeatureVersion", row.ModelVersion),
                row.CreatedAtUtc,
                int(getattr(row, "CandidateCount", len(predictions_df))),
                getattr(row, "ExplanationStatus", "pending"),
            )
            for row in predictions_df.itertuples(index=False)
        ]
        executemany(self.connection, sql, rows)

    @staticmethod
    def _json_default(value):
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        if hasattr(value, "item"):
            return value.item()
        return str(value)

    @classmethod
    def _json_value(cls, value):
        if value is None or value is pd.NA:
            return None
        try:
            missing = pd.isna(value)
            if not hasattr(missing, "__len__") and bool(missing):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "item"):
            return value.item()
        return value

    @classmethod
    def _feature_json_by_pair(
        cls,
        feature_df: pd.DataFrame,
        feature_columns: list[str],
    ) -> dict[tuple[str, str], str]:
        if feature_df.empty:
            return {}
        available = [column for column in feature_columns if column in feature_df.columns]
        result: dict[tuple[str, str], str] = {}
        for row in feature_df[["OrderSalesforceId", "ProviderSalesforceId", *available]].itertuples(index=False, name=None):
            pair_key = (str(row[0]), str(row[1]))
            values = {
                name: cls._json_value(value)
                for name, value in zip(available, row[2:])
            }
            result[pair_key] = json.dumps(values, default=cls._json_default, allow_nan=False)
        return result

    @classmethod
    def _shap_json_by_pair(cls, shap_rows: list[dict]) -> dict[tuple[str, str], str]:
        grouped: dict[tuple[str, str], dict[str, object]] = {}
        for row in shap_rows or []:
            pair_key = (str(row["OrderSalesforceId"]), str(row["ProviderSalesforceId"]))
            grouped.setdefault(pair_key, {})[str(row["FeatureName"])] = cls._json_value(row["ShapValue"])
        return {
            pair_key: json.dumps(values, default=cls._json_default, allow_nan=False)
            for pair_key, values in grouped.items()
        }

    def write_inference_results(
        self,
        predictions_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        shap_rows: list[dict],
        feature_columns: list[str],
        *,
        result_status: str,
        shap_status: str,
        match_direction: str = "ORDER_TO_PROVIDER",
        additional_attributes_df: pd.DataFrame | None = None,
        candidate_count: int | None = None,
    ) -> None:
        """Write one consolidated row per provider/order pair."""
        if predictions_df.empty:
            return
        feature_json = self._feature_json_by_pair(feature_df, feature_columns)
        shap_json = self._shap_json_by_pair(shap_rows)
        enrichment_json: dict[tuple[str, str], str] = {}
        enrichment_status: dict[tuple[str, str], str] = {}
        if additional_attributes_df is not None and not additional_attributes_df.empty:
            for row in additional_attributes_df.itertuples(index=False):
                key = (str(row.OrderSalesforceId), str(row.ProviderSalesforceId))
                enrichment_json[key] = str(row.AdditionalAttributesJson)
                enrichment_status[key] = str(getattr(row, "EnrichmentStatus", "COMPLETE"))
        sql = f"""
        INSERT INTO {self.settings.inference_results_table}
        (
            InferenceRunId, OrderSalesforceId, ProviderSalesforceId,
            PredictionScore, ProviderRank, OrderRank, ModelFamily,
            BusinessModelVersion, FeatureVersion, ScoredAtUtc,
            FeatureValuesJson, ShapValuesJson, ResultStatus,
            ShapStatus, MatchDirection, CreatedAtUtc, UpdatedAtUtc,
            CandidateCount, AdditionalAttributesJson, EnrichmentStatus,
            EnrichmentUpdatedAtUtc
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, SYSUTCDATETIME(), SYSUTCDATETIME(), ?, ?, ?, SYSUTCDATETIME())
        """
        rows = []
        for row in predictions_df.itertuples(index=False):
            provider_id = str(row.ProviderSalesforceId)
            model_version = str(getattr(row, "ModelVersion", self.settings.model_version))
            rows.append(
                (
                    str(row.InferenceRunId),
                    str(row.OrderSalesforceId),
                    provider_id,
                    float(row.PredictionScore),
                    int(row.ProviderRank) if match_direction == "ORDER_TO_PROVIDER" else None,
                    int(row.ProviderRank) if match_direction == "PROVIDER_TO_ORDER" else None,
                    str(getattr(row, "ModelFamily", "opm_lightgbm")),
                    model_version,
                    str(getattr(row, "FeatureVersion", model_version)),
                    getattr(row, "CreatedAtUtc", pd.Timestamp.utcnow().isoformat()),
                    feature_json.get((str(row.OrderSalesforceId), provider_id), "{}"),
                    shap_json.get((str(row.OrderSalesforceId), provider_id)),
                    result_status,
                    "COMPUTED" if (str(row.OrderSalesforceId), provider_id) in shap_json else shap_status,
                    match_direction,
                    candidate_count,
                    enrichment_json.get((str(row.OrderSalesforceId), provider_id)),
                    enrichment_status.get((str(row.OrderSalesforceId), provider_id), "PENDING"),
                )
            )
        existing_keys: set[tuple[str, str, str]] = set()
        order_provider_keys = [(row[0], row[1], row[2]) for row in rows]
        if order_provider_keys:
            existing = fetch_dataframe(
                self.connection,
                f"""
                SELECT InferenceRunId, OrderSalesforceId, ProviderSalesforceId
                FROM {self.settings.inference_results_table}
                WHERE InferenceRunId = ?
                  AND ProviderSalesforceId IN
                  (
                      SELECT [value]
                      FROM OPENJSON(CAST(? AS nvarchar(max)))
                  )
                """,
                [rows[0][0], json.dumps([row[2] for row in rows])],
            )
            if not existing.empty:
                existing_keys = {
                    (str(row.InferenceRunId), str(row.OrderSalesforceId), str(row.ProviderSalesforceId))
                    for row in existing.itertuples(index=False)
                }

        insert_rows = [row for row in rows if (row[0], row[1], row[2]) not in existing_keys]
        update_rows = [
            (
                row[1], row[3], row[4], row[5], row[6], row[7], row[8],
                row[9], row[10], row[11], row[12], row[13], row[14], row[15], row[16], row[17], row[0], row[1], row[2],
            )
            for row in rows
            if (row[0], row[1], row[2]) in existing_keys
        ]
        if insert_rows:
            executemany(self.connection, sql, insert_rows, fast=True)
        if update_rows:
            update_sql = f"""
            UPDATE {self.settings.inference_results_table}
            SET OrderSalesforceId = ?,
                PredictionScore = ?,
                ProviderRank = ?,
                OrderRank = ?,
                ModelFamily = ?,
                BusinessModelVersion = ?,
                FeatureVersion = ?,
                ScoredAtUtc = ?,
                FeatureValuesJson = ?,
                ShapValuesJson = ?,
                ResultStatus = ?,
                ShapStatus = ?,
                MatchDirection = ?,
                CandidateCount = ?,
                AdditionalAttributesJson = ?,
                EnrichmentStatus = ?,
                EnrichmentUpdatedAtUtc = SYSUTCDATETIME(),
                UpdatedAtUtc = SYSUTCDATETIME()
            WHERE InferenceRunId = ?
              AND OrderSalesforceId = ?
              AND ProviderSalesforceId = ?
            """
            executemany(self.connection, update_sql, update_rows, fast=True)

    def update_inference_enrichment(
        self,
        inference_run_id: str,
        attributes_df: pd.DataFrame,
        candidate_count: int,
    ) -> None:
        """Bulk-update enrichment JSON for an inference run in one transaction."""
        if attributes_df.empty:
            return
        sql = f"""
        UPDATE {self.settings.inference_results_table}
        SET CandidateCount = ?,
            AdditionalAttributesJson = ?,
            EnrichmentStatus = ?,
            EnrichmentUpdatedAtUtc = SYSUTCDATETIME(),
            UpdatedAtUtc = SYSUTCDATETIME()
        WHERE InferenceRunId = ?
          AND OrderSalesforceId = ?
          AND ProviderSalesforceId = ?
        """
        rows = [
            (
                int(candidate_count),
                str(row.AdditionalAttributesJson),
                str(getattr(row, "EnrichmentStatus", "COMPLETE")),
                str(inference_run_id),
                str(row.OrderSalesforceId),
                str(row.ProviderSalesforceId),
            )
            for row in attributes_df.itertuples(index=False)
        ]
        executemany(self.connection, sql, rows, fast=True)

    def update_inference_result_payloads(
        self,
        predictions_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        shap_rows: list[dict],
        additional_attributes_df: pd.DataFrame,
        feature_columns: list[str],
        *,
        candidate_count: int,
    ) -> None:
        """Bulk-update SHAP/enrichment payloads after base rows exist."""
        if predictions_df.empty:
            return
        feature_json = self._feature_json_by_pair(feature_df, feature_columns)
        shap_json = self._shap_json_by_pair(shap_rows)
        attrs_json = {}
        if additional_attributes_df is not None and not additional_attributes_df.empty:
            attrs_json = {
                (str(row.OrderSalesforceId), str(row.ProviderSalesforceId)): str(row.AdditionalAttributesJson)
                for row in additional_attributes_df.itertuples(index=False)
            }
        sql = f"""
        UPDATE {self.settings.inference_results_table}
        SET FeatureValuesJson = ?,
            ShapValuesJson = ?,
            ShapStatus = ?,
            CandidateCount = ?,
            AdditionalAttributesJson = ?,
            EnrichmentStatus = ?,
            EnrichmentUpdatedAtUtc = SYSUTCDATETIME(),
            UpdatedAtUtc = SYSUTCDATETIME()
        WHERE InferenceRunId = ?
          AND OrderSalesforceId = ?
          AND ProviderSalesforceId = ?
        """
        rows = []
        for row in predictions_df.itertuples(index=False):
            key = (str(row.OrderSalesforceId), str(row.ProviderSalesforceId))
            rows.append(
                (
                    feature_json.get(key, "{}"),
                    shap_json.get(key),
                    "COMPUTED" if key in shap_json else "PENDING",
                    int(candidate_count),
                    attrs_json.get(key),
                    "COMPLETE" if key in attrs_json else "PENDING",
                    str(row.InferenceRunId),
                    key[0],
                    key[1],
                )
            )
        executemany(self.connection, sql, rows, fast=True)

    def write_timings(self, timing_rows: list[dict]) -> None:
        if not timing_rows:
            return
        sql = f"INSERT INTO {self.settings.timing_table} (InferenceRunId, OrderSalesforceId, Stage, StartedAtUtc, ElapsedSeconds, [RowCount], Status, Details) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        rows = [
            (
                row["InferenceRunId"],
                row["OrderSalesforceId"],
                row["Stage"],
                row["StartedAtUtc"],
                float(row["ElapsedSeconds"]),
                row["RowCount"],
                row["Status"],
                row["Details"],
            )
            for row in timing_rows
        ]
        executemany(self.connection, sql, rows)

    def write_filter_audits(self, filter_rows: list[dict]) -> None:
        if not self.settings.filter_audit_table or not filter_rows:
            return
        sql = f"INSERT INTO {self.settings.filter_audit_table} (InferenceRunId, OrderSalesforceId, FilterVersion, Stage, RowsBefore, RowsAfter, RowsRemoved) VALUES (?, ?, ?, ?, ?, ?, ?)"
        rows = [
            (
                row["InferenceRunId"],
                row["OrderSalesforceId"],
                row["FilterVersion"],
                row["Stage"],
                row["RowsBefore"],
                row["RowsAfter"],
                row["RowsRemoved"],
            )
            for row in filter_rows
        ]
        executemany(self.connection, sql, rows)

    def write_feature_audits(self, feature_df: pd.DataFrame) -> None:
        write_feature_audit_rows(self.connection, self.settings, build_feature_audit_rows(feature_df))

    def write_shap_values(self, shap_rows: list[dict]) -> None:
        if not self.settings.shap_enabled or not self.settings.shap_table or not shap_rows:
            return
        sql = f"INSERT INTO {self.settings.shap_table} (InferenceRunId, OrderSalesforceId, ProviderSalesforceId, FeatureName, ShapValue) VALUES (?, ?, ?, ?, ?)"
        rows = [
            (
                row["InferenceRunId"],
                row["OrderSalesforceId"],
                row["ProviderSalesforceId"],
                row["FeatureName"],
                row["ShapValue"],
            )
            for row in shap_rows
        ]
        executemany(self.connection, sql, rows, fast=True)

    def write_shap_job(self, job_rows: list[dict]) -> None:
        self.write_shap_values(job_rows)

    def close(self) -> None:
        close = getattr(self.connection, "close", None)
        if callable(close):
            close()

    def _load_for_column(
        self,
        table_name: str,
        column_candidates: list[str],
        values: list[str],
        optional: bool = False,
        source_kind: str | None = None,
    ) -> pd.DataFrame:
        if not values:
            return pd.DataFrame()
        if optional and not self.table_exists(table_name):
            return pd.DataFrame()
        join_col = column_candidates[0]
        projections = {
            "licenses": {
                "npi": ("npi", "NPI", "Npi"),
                "state_abbrev": ("state_abbrev", "State", "state"),
                "license_start_date": ("license_start_date", "start_date", "StartDate", "EffectiveDate"),
                "license_end_date": ("license_end_date", "end_date", "EndDate", "ExpirationDate"),
            },
            "training": {
                "npi": ("npi", "NPI", "Npi"),
                "training_type": ("training_type", "TrainingType", "Type"),
                "training_years_start": ("training_years_start", "TrainingYearsStart", "StartYear"),
            },
            "procedures": {
                "npi": ("npi", "NPI", "Npi"),
                "last_claim_date": ("last_claim_date", "LastClaimDate", "ClaimDate"),
                "procedure_code": ("procedure_code", "ProcedureCode", "Code"),
            },
            "presents": {
                "ProviderSalesforceId": ("ProviderSalesforceId",),
                "PresentDate": ("PresentDate", "CreatedDate"),
                "PresentOrderId": ("PresentOrderId", "OrderSalesforceId", "OrderId"),
            },
            "job_responses": {
                "ProviderSalesforceId": ("ProviderSalesforceId",),
                "DateofResponse": ("DateofResponse", "ResponseDate", "CreatedDate"),
                "OrderSalesforceId": ("OrderSalesforceId", "OrderId"),
            },
        }
        logical_columns = projections.get(source_kind or "")
        if logical_columns:
            resolved = self._resolved_columns(table_name, logical_columns)
            key_expression = resolved.get(join_col)
            if not key_expression or key_expression == "NULL":
                return pd.DataFrame(columns=list(logical_columns))
            select_list = ",\n            ".join(
                f"{expression} AS [{logical}]"
                for logical, expression in resolved.items()
            )
        else:
            # Keep this path for compatibility with callers that provide their
            # own projection, but do not use SELECT * for inference sources.
            key_expression = f"[{join_col}]"
            select_list = key_expression
        sql = f"""
        SELECT {select_list}
        FROM {table_name}
        WHERE {key_expression} IN (
            SELECT [value] FROM OPENJSON(CAST(? AS nvarchar(max)))
        )
        """
        return fetch_dataframe(self.connection, sql, [json.dumps(values)])


def build_feature_audit_rows(feature_df: pd.DataFrame) -> list[dict]:
    if feature_df.empty:
        return []
    rows: list[dict] = []
    for row in feature_df.itertuples(index=False):
        feature_completeness = getattr(row, "FeatureCompleteness", None)
        missing_features = getattr(row, "MissingFeatures", [])
        for feature_name in feature_df.columns:
            if feature_name in {"InferenceRunId", "OrderSalesforceId", "ProviderSalesforceId", "EntryDate", "is_presented", "FeatureCompleteness", "MissingFeatures"}:
                continue
            feature_value = getattr(row, feature_name)
            rows.append(
                {
                    "InferenceRunId": row.InferenceRunId,
                    "OrderSalesforceId": row.OrderSalesforceId,
                    "ProviderSalesforceId": row.ProviderSalesforceId,
                    "FeatureName": feature_name,
                    "FeatureValue": None if pd.isna(feature_value) else str(feature_value),
                    "FeatureCompleteness": feature_completeness,
                    "IsMissing": feature_name in missing_features,
                }
            )
    return rows


def write_feature_audit_rows(connection, settings: Settings, feature_rows: list[dict]) -> None:
    if not settings.feature_audit_table or not feature_rows:
        return
    columns = ["InferenceRunId", "OrderSalesforceId", "ProviderSalesforceId", "FeatureName", "FeatureValue"]
    optional_columns = []
    if any(row.get("FeatureCompleteness") is not None for row in feature_rows):
        optional_columns.append("FeatureCompleteness")
    if any(row.get("IsMissing") is not None for row in feature_rows):
        optional_columns.append("IsMissing")
    all_columns = columns + optional_columns
    placeholders = ", ".join("?" for _ in all_columns)
    sql = f"INSERT INTO {settings.feature_audit_table} ({', '.join(all_columns)}) VALUES ({placeholders})"
    rows = [tuple(row.get(column) for column in all_columns) for row in feature_rows]
    executemany(connection, sql, rows)
