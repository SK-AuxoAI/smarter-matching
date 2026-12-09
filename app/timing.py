from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from time import perf_counter
from traceback import format_exception_only
from typing import Iterator


@dataclass
class TimingRow:
    InferenceRunId: str
    OrderSalesforceId: str
    Stage: str
    StartedAtUtc: str
    ElapsedSeconds: float
    RowCount: int | None = None
    Status: str = "SUCCESS"
    Details: str = ""


@dataclass
class FilterAuditRow:
    InferenceRunId: str
    OrderSalesforceId: str
    FilterVersion: str
    Stage: str
    RowsBefore: int | None
    RowsAfter: int | None
    RowsRemoved: int | None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_timing_summary(timing_rows: list[dict], persistence_status: str) -> dict:
    by_stage = {row["Stage"]: float(row["ElapsedSeconds"]) for row in timing_rows}
    return {
        "total_elapsed_seconds": by_stage.get("total_request_time", 0.0),
        "order_load_seconds": by_stage.get("order_load", 0.0),
        "feature_preparation_seconds": by_stage.get("feature_preparation", 0.0),
        "model_inference_seconds": by_stage.get("model_inference", 0.0),
        "output_persistence_seconds": by_stage.get("output_persistence", 0.0),
        "output_persistence": persistence_status,
    }


class TimingRecorder:
    def __init__(self, inference_run_id: str, order_id: str) -> None:
        self.inference_run_id = inference_run_id
        self.order_id = order_id
        self.rows: list[TimingRow] = []
        self.filter_rows: list[FilterAuditRow] = []

    def mark_failure(self, error: Exception) -> None:
        if not self.rows:
            self.record("total_request_time", utc_now_iso(), 0.0, status="FAILED", details="".join(format_exception_only(type(error), error)).strip())
            return
        self.rows[-1].Status = "FAILED"
        if not self.rows[-1].Details:
            self.rows[-1].Details = "".join(format_exception_only(type(error), error)).strip()

    def record(
        self,
        stage: str,
        started_at: str,
        elapsed_seconds: float,
        row_count: int | None = None,
        status: str = "SUCCESS",
        details: str | None = None,
    ) -> None:
        self.rows.append(
            TimingRow(
                InferenceRunId=self.inference_run_id,
                OrderSalesforceId=self.order_id,
                Stage=stage,
                StartedAtUtc=started_at,
                ElapsedSeconds=float(elapsed_seconds),
                RowCount=None if row_count is None else int(row_count),
                Status=status,
                Details=details or "",
            )
        )

    def record_filter(self, filter_version: str, stage: str, before_count: int | None, after_count: int | None) -> None:
        removed = None if before_count is None or after_count is None else int(before_count - after_count)
        self.filter_rows.append(
            FilterAuditRow(
                InferenceRunId=self.inference_run_id,
                OrderSalesforceId=self.order_id,
                FilterVersion=filter_version,
                Stage=stage,
                RowsBefore=None if before_count is None else int(before_count),
                RowsAfter=None if after_count is None else int(after_count),
                RowsRemoved=removed,
            )
        )

    def as_dicts(self) -> list[dict]:
        return [asdict(row) for row in self.rows]

    def filters_as_dicts(self) -> list[dict]:
        return [asdict(row) for row in self.filter_rows]


@contextmanager
def timed_stage(recorder: TimingRecorder, stage: str, details: str | None = None) -> Iterator[dict]:
    started_at = utc_now_iso()
    t0 = perf_counter()
    state: dict = {"row_count": None, "status": "SUCCESS", "details": details or ""}
    try:
        yield state
    except Exception:
        recorder.record(stage, started_at, perf_counter() - t0, row_count=state["row_count"], status="FAILED", details=state["details"])
        raise
    recorder.record(stage, started_at, perf_counter() - t0, row_count=state["row_count"], status=state["status"], details=state["details"])
