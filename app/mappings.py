from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd


TOKEN_SPLIT_RE = re.compile(r"\s+")
DELIMITER_SPLIT_RE = re.compile(r"[,;|]")


def normalized_scalar(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    return TOKEN_SPLIT_RE.sub(" ", text).strip()


def direct_tokens(value: object) -> set[str]:
    if value is None:
        return set()
    raw = str(value).strip().lower()
    if not raw:
        return set()
    return {normalized_scalar(part) for part in DELIMITER_SPLIT_RE.split(raw) if normalized_scalar(part)}


@lru_cache(maxsize=128)
def _tokenize_cached(value: str) -> tuple[str, ...]:
    return tuple(sorted(direct_tokens(value)))


def tokenize_series(series: pd.Series) -> pd.Series:
    filled = series.fillna("").astype(str)
    return filled.map(lambda value: set(_tokenize_cached(value)))


def build_mapping_pairs(df: pd.DataFrame) -> dict[tuple[str, str], str]:
    if df.empty:
        return {}
    pairs: dict[tuple[str, str], str] = {}
    for order_token, clinician_token, relation in df[["order_token", "clinician_token", "relation"]].itertuples(index=False, name=None):
        normalized_order = normalized_scalar(order_token)
        normalized_clinician = normalized_scalar(clinician_token)
        if normalized_order and normalized_clinician:
            pairs[(normalized_order, normalized_clinician)] = normalized_scalar(relation)
    return pairs


def token_match(order_tokens: set[str], clinician_tokens: set[str], mapping_pairs: dict[tuple[str, str], str]) -> float | None:
    if not order_tokens or not clinician_tokens:
        return None
    if order_tokens & clinician_tokens:
        return 1.0
    for order_token in order_tokens:
        for clinician_token in clinician_tokens:
            relation = mapping_pairs.get((order_token, clinician_token), "")
            if relation in {"match", "close"}:
                return 1.0
    return 0.0


def token_match_series(
    order_tokens: pd.Series,
    clinician_tokens: pd.Series,
    mapping_pairs: dict[tuple[str, str], str],
) -> pd.Series:
    """Match token series while avoiding nested mapping loops per row.

    Order fields are constant across the candidate frame for a single
    inference.  When that is true, resolve the acceptable clinician-token set
    once and use a single set intersection per candidate.
    """
    if order_tokens.empty:
        return pd.Series(index=clinician_tokens.index, dtype="float32")
    first = order_tokens.iloc[0]
    constant_order = order_tokens.map(lambda value: value == first).all()
    if constant_order:
        order_token_set = set(first)
        allowed = set(order_token_set)
        allowed.update(
            clinician_token
            for (order_token, clinician_token), relation in mapping_pairs.items()
            if order_token in order_token_set and relation in {"match", "close"}
        )

        def match(tokens: set[str]) -> float | None:
            if not tokens or not allowed:
                return None
            return float(bool(tokens & allowed))

        return clinician_tokens.map(match).astype("float32")
    return pd.Series(
        [token_match(order, clinician, mapping_pairs) for order, clinician in zip(order_tokens, clinician_tokens)],
        index=clinician_tokens.index,
        dtype="float32",
    )
