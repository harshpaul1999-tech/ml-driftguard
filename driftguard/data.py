from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def load_frame(path: str | Path, parse_dates: Iterable[str] | None = None) -> pd.DataFrame:
    source = Path(path).expanduser()
    suffix = source.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(source, parse_dates=list(parse_dates) if parse_dates else None)
        except ValueError as exc:
            message = str(exc)
            if parse_dates and "parse_dates" in message:
                return pd.read_csv(source)
            raise
    if suffix == ".json":
        return pd.read_json(source)
    raise ValueError(f"Unsupported dataset format: {source.suffix}")


def coerce_binary_target(series: pd.Series) -> pd.Series:
    if series.dtype.kind in {"i", "u", "f", "b"}:
        return pd.to_numeric(series, errors="coerce").fillna(0).astype(int).clip(0, 1)

    normalized = series.fillna("").astype(str).str.lower().str.strip()
    positives = {"1", "true", "yes", "y", "churn", "left", "leave"}
    return normalized.isin(positives).astype(int)


def _is_numeric_like(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return True
    converted = pd.to_numeric(series.dropna(), errors="coerce")
    if converted.empty:
        return False
    return float(converted.notna().mean()) >= 0.9


def infer_feature_columns(
    frame: pd.DataFrame,
    *,
    target_column: str,
    timestamp_column: str | None = None,
    id_column: str | None = None,
    exclusions: Iterable[str] | None = None,
) -> tuple[list[str], list[str]]:
    excluded = {target_column}
    if timestamp_column:
        excluded.add(timestamp_column)
    if id_column:
        excluded.add(id_column)
    if exclusions:
        excluded.update(exclusions)

    numeric_features: list[str] = []
    categorical_features: list[str] = []

    for column in frame.columns:
        if column in excluded:
            continue
        series = frame[column]
        if _is_numeric_like(series):
            numeric_features.append(column)
        elif pd.api.types.is_datetime64_any_dtype(series):
            continue
        else:
            categorical_features.append(column)

    return numeric_features, categorical_features


def split_frame(
    frame: pd.DataFrame,
    *,
    target_column: str,
    timestamp_column: str | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned = frame.dropna(subset=[target_column]).copy().reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("Training frame is empty after dropping missing targets.")

    if timestamp_column and timestamp_column in cleaned.columns:
        timestamps = pd.to_datetime(cleaned[timestamp_column], errors="coerce")
        if timestamps.notna().sum() >= max(2, int(len(cleaned) * 0.6)):
            ordered = cleaned.assign(_event_time=timestamps).sort_values("_event_time")
            split_index = int(round(len(ordered) * (1.0 - test_size)))
            split_index = min(max(split_index, 1), len(ordered) - 1)
            train_df = ordered.iloc[:split_index].drop(columns=["_event_time"]).reset_index(drop=True)
            test_df = ordered.iloc[split_index:].drop(columns=["_event_time"]).reset_index(drop=True)
            return train_df, test_df

    rng = np.random.default_rng(random_state)
    y = cleaned[target_column].to_numpy()
    labels = np.unique(y)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in labels:
        label_indices = np.where(y == label)[0]
        if len(label_indices) == 0:
            continue
        rng.shuffle(label_indices)
        n_test = int(round(len(label_indices) * test_size))
        if len(label_indices) > 1:
            n_test = min(max(n_test, 1), len(label_indices) - 1)
        else:
            n_test = 0
        test_indices.extend(label_indices[:n_test].tolist())
        train_indices.extend(label_indices[n_test:].tolist())

    if not train_indices:
        raise ValueError("Unable to create a training split.")
    if not test_indices:
        if len(train_indices) > 1:
            test_indices = [train_indices[-1]]
            train_indices = train_indices[:-1]
        else:
            test_indices = train_indices[:]

    train_df = cleaned.iloc[sorted(train_indices)].reset_index(drop=True)
    test_df = cleaned.iloc[sorted(test_indices)].reset_index(drop=True)
    return train_df, test_df


def dataset_profile(frame: pd.DataFrame, *, target_column: str | None = None) -> dict[str, object]:
    profile: dict[str, object] = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "missing_rate": {column: float(frame[column].isna().mean()) for column in frame.columns},
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
    }
    if target_column and target_column in frame.columns:
        target = coerce_binary_target(frame[target_column])
        profile["target_rate"] = float(target.mean()) if len(target) else 0.0
        profile["class_balance"] = {
            "positive": int(target.sum()),
            "negative": int((1 - target).sum()),
        }
    return profile
