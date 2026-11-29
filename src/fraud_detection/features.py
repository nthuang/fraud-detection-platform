from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_COLUMNS = (
    "type", "amount", "log_amount", "recipient_is_merchant", "hour_sin",
    "hour_cos", "recipient_prior_count", "recipient_prior_total",
    "recipient_prior_mean", "recipient_hours_since_last", "recipient_is_new",
    "amount_to_recipient_mean",
)
RAW_COLUMNS = ("step", "type", "amount", "nameDest")
TYPES = frozenset(("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"))
NULLABLE = frozenset(("recipient_prior_mean", "recipient_hours_since_last", "amount_to_recipient_mean"))


def _select(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame")
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate input columns")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return frame.loc[:, list(columns)].copy()


def _numeric(series: pd.Series, nullable: bool = False) -> pd.Series:
    if nullable and series.isna().all():
        return pd.Series(np.nan, index=series.index, name=series.name, dtype=float)
    if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"{series.name} must be numeric")
    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(values).any() or (not nullable and np.isnan(values).any()):
        raise ValueError(f"Invalid nonfinite values in {series.name}")
    return pd.Series(values, index=series.index, name=series.name)


def validate_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate only the raw fields consumed by the model, never labels or balances."""
    out = _select(frame, RAW_COLUMNS)
    steps = _numeric(out.step)
    if ((steps < 1) | (steps > np.iinfo(np.int16).max) | (steps % 1 != 0)).any():
        raise ValueError("step must be a positive integer within int16 range")
    out["step"] = steps.astype("int16")
    out["amount"] = _numeric(out.amount)
    if (out.amount < 0).any():
        raise ValueError("amount must be nonnegative")
    if not out.type.isin(TYPES).all():
        raise ValueError("Unknown or missing PaySim transaction type")
    if out.nameDest.isna().any() or not out.nameDest.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("nameDest must be a nonempty string")
    out["type"] = out.type.astype("category")
    out["nameDest"] = out.nameDest.astype("category")
    return out


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and order engineered inputs; preserve native missing values."""
    out = _select(frame, FEATURE_COLUMNS)
    if not out.type.isin(TYPES).all():
        raise ValueError("Unknown or missing PaySim transaction type")
    out["type"] = out.type.astype("category")
    for col in FEATURE_COLUMNS[1:]:
        out[col] = _numeric(out[col], col in NULLABLE)
    for col in ("recipient_is_new", "recipient_is_merchant"):
        if not out[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be binary")
        out[col] = out[col].astype("int8")
    count = out.recipient_prior_count
    if ((count < 0) | (count % 1 != 0) | (count >= 2**63)).any():
        raise ValueError("recipient_prior_count must be a nonnegative integer")
    out["recipient_prior_count"] = count.astype("int64")
    for col in ("amount", "log_amount", "recipient_prior_total", "recipient_prior_mean", "amount_to_recipient_mean"):
        if (out[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot be negative")
    for col in ("hour_sin", "hour_cos"):
        if (out[col].abs() > 1 + 1e-12).any():
            raise ValueError(f"{col} out of range")
    if (out.recipient_hours_since_last.dropna() <= 0).any():
        raise ValueError("recipient_hours_since_last must be positive when present")
    if not (out.recipient_is_new == (out.recipient_prior_count == 0)).all():
        raise ValueError("recipient_is_new disagrees with recipient history")
    return out


def engineer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return the 12 model features in input row order, preserving the input index.

    Supply the entire relevant chronological history, not just today's batch.
    All same-hour transactions share identical prior recipient statistics.
    Labels and balance columns are deliberately ignored.
    """
    df = validate_raw(transactions)
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="category" if c == "type" else "int8" if c in ("recipient_is_new", "recipient_is_merchant") else "int64" if c == "recipient_prior_count" else "float64") for c in FEATURE_COLUMNS}, index=df.index)
    df["log_amount"] = np.log1p(df.amount)
    df["recipient_is_merchant"] = df.nameDest.str.startswith("M").astype("int8")
    hour = (df.step - 1) % 24
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    history = (df.groupby(["nameDest", "step"], sort=False, observed=True)
        .agg(hourly_count=("amount", "count"), hourly_total=("amount", "sum"))
        .reset_index().sort_values(["nameDest", "step"]).reset_index(drop=True))
    groups = history.groupby("nameDest", sort=False, observed=True)
    history["recipient_prior_count"] = groups.hourly_count.cumsum() - history.hourly_count
    history["recipient_prior_total"] = groups.hourly_total.cumsum() - history.hourly_total
    history["recipient_prior_mean"] = history.recipient_prior_total / history.recipient_prior_count.replace(0, np.nan)
    history["recipient_hours_since_last"] = history.step - groups.step.shift(1)
    history["recipient_is_new"] = (history.recipient_prior_count == 0).astype("int8")
    df["_row_position"] = np.arange(len(df))
    result = df.merge(history.drop(columns=["hourly_count", "hourly_total"]), on=["nameDest", "step"], how="left", sort=False, validate="many_to_one")
    result = result.sort_values("_row_position", kind="stable")
    result["amount_to_recipient_mean"] = result.amount / result.recipient_prior_mean.replace(0, np.nan)
    result.index = transactions.index
    return validate_features(result)
