from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .monitor import classification_metrics


def _series_or_missing(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return frame[column]
    return pd.Series([np.nan] * len(frame), index=frame.index, dtype="float64")


@dataclass
class TabularPreprocessor:
    numeric_features: list[str]
    categorical_features: list[str]
    numeric_medians: dict[str, float] = field(default_factory=dict)
    numeric_means: dict[str, float] = field(default_factory=dict)
    numeric_stds: dict[str, float] = field(default_factory=dict)
    categorical_levels: dict[str, list[str]] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    fitted: bool = False

    def fit(self, frame: pd.DataFrame) -> "TabularPreprocessor":
        self.feature_names = []
        self.numeric_medians.clear()
        self.numeric_means.clear()
        self.numeric_stds.clear()
        self.categorical_levels.clear()

        for column in self.numeric_features:
            raw = pd.to_numeric(_series_or_missing(frame, column), errors="coerce")
            median = float(raw.median()) if raw.notna().any() else 0.0
            filled = raw.fillna(median).astype(float)
            mean = float(filled.mean()) if len(filled) else 0.0
            std = float(filled.std(ddof=0)) if len(filled) else 1.0
            if not std or np.isnan(std):
                std = 1.0
            self.numeric_medians[column] = median
            self.numeric_means[column] = mean
            self.numeric_stds[column] = std
            self.feature_names.extend([column, f"{column}__missing"])

        for column in self.categorical_features:
            series = _series_or_missing(frame, column).fillna("__missing__").astype(str)
            levels = sorted(set(series.tolist()) | {"__missing__"})
            self.categorical_levels[column] = levels
            self.feature_names.extend([f"{column}__{level}" for level in levels])

        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fit before transform.")

        parts: list[pd.DataFrame] = []
        index = frame.index

        for column in self.numeric_features:
            raw = pd.to_numeric(_series_or_missing(frame, column), errors="coerce")
            missing_flag = raw.isna().astype(float)
            filled = raw.fillna(self.numeric_medians.get(column, 0.0)).astype(float)
            std = self.numeric_stds.get(column, 1.0) or 1.0
            centered = (filled - self.numeric_means.get(column, 0.0)) / std
            parts.append(
                pd.DataFrame(
                    {
                        column: centered,
                        f"{column}__missing": missing_flag,
                    },
                    index=index,
                )
            )

        for column in self.categorical_features:
            series = _series_or_missing(frame, column).fillna("__missing__").astype(str)
            dummies = pd.get_dummies(series, prefix=column, prefix_sep="__")
            expected = [f"{column}__{level}" for level in self.categorical_levels.get(column, [])]
            dummies = dummies.reindex(columns=expected, fill_value=0.0)
            parts.append(dummies.astype(float))

        if parts:
            features = pd.concat(parts, axis=1)
        else:
            features = pd.DataFrame(index=index)

        features = features.reindex(columns=self.feature_names, fill_value=0.0)
        return features.to_numpy(dtype=float)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


@dataclass
class LogisticRegressionGD:
    learning_rate: float = 0.05
    epochs: int = 800
    l2: float = 0.001
    class_weight: str | None = "balanced"
    tol: float = 1e-6
    weights: np.ndarray | None = None
    bias: float = 0.0
    history: list[dict[str, float]] = field(default_factory=list)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(
        self,
        X: np.ndarray,
        y: Iterable[int],
        *,
        sample_weight: Iterable[float] | None = None,
    ) -> "LogisticRegressionGD":
        features = np.asarray(X, dtype=float)
        labels = np.asarray(list(y), dtype=float).reshape(-1)
        n_samples, n_features = features.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.history = []

        if sample_weight is not None:
            weights = np.asarray(list(sample_weight), dtype=float).reshape(-1)
        elif self.class_weight == "balanced":
            positive = max(float(labels.sum()), 1.0)
            negative = max(float(n_samples - labels.sum()), 1.0)
            weights = np.where(labels == 1, negative / positive, 1.0)
        else:
            weights = np.ones_like(labels, dtype=float)

        weights = weights / max(float(weights.mean()), 1e-9)
        total_weight = float(weights.sum())

        previous_loss = float("inf")
        for epoch in range(self.epochs):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                logits = features @ self.weights + self.bias
                probabilities = self._sigmoid(logits)
                error = (probabilities - labels) * weights
                gradient_w = (features.T @ error) / total_weight + self.l2 * self.weights
                gradient_b = float(error.sum() / total_weight)

            gradient_w = np.nan_to_num(gradient_w, nan=0.0, posinf=0.0, neginf=0.0)
            gradient_b = float(np.nan_to_num(gradient_b, nan=0.0, posinf=0.0, neginf=0.0))
            gradient_norm = float(np.linalg.norm(gradient_w))
            if gradient_norm > 25.0:
                gradient_w = gradient_w * (25.0 / gradient_norm)
            gradient_b = float(np.clip(gradient_b, -25.0, 25.0))

            self.weights = np.clip(self.weights - self.learning_rate * gradient_w, -25.0, 25.0)
            self.bias = float(np.clip(self.bias - self.learning_rate * gradient_b, -25.0, 25.0))

            clipped = np.clip(probabilities, 1e-9, 1.0 - 1e-9)
            loss = float(
                -np.sum(weights * (labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))
                / total_weight
                + 0.5 * self.l2 * float(np.sum(self.weights ** 2))
            )
            self.history.append({"epoch": float(epoch), "loss": loss})

            if abs(previous_loss - loss) < self.tol:
                break
            previous_loss = loss

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model has not been fit yet.")
        features = np.asarray(X, dtype=float)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            positive = self._sigmoid(features @ self.weights + self.bias)
        negative = 1.0 - positive
        return np.column_stack([negative, positive])

    def predict(self, X: np.ndarray, *, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


@dataclass
class ModelBundle:
    preprocessor: TabularPreprocessor
    model: LogisticRegressionGD
    target_column: str
    feature_columns: list[str]
    metadata: dict[str, object] = field(default_factory=dict)
    metrics: dict[str, object] = field(default_factory=dict)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.preprocessor.transform(frame)
        return self.model.predict_proba(matrix)[:, 1]

    def predict(self, frame: pd.DataFrame, *, threshold: float = 0.5) -> np.ndarray:
        matrix = self.preprocessor.transform(frame)
        return self.model.predict(matrix, threshold=threshold)

    def predict_frame(self, frame: pd.DataFrame, *, threshold: float = 0.5) -> pd.DataFrame:
        output = frame.copy()
        probabilities = self.predict_proba(frame)
        output["prediction_probability"] = probabilities
        output["prediction"] = (probabilities >= threshold).astype(int)
        return output

    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        threshold: float = 0.5,
    ) -> dict[str, float]:
        if self.target_column not in frame.columns:
            raise ValueError(f"Missing target column '{self.target_column}' for evaluation.")
        targets = frame[self.target_column]
        probabilities = self.predict_proba(frame)
        return classification_metrics(targets, probabilities, threshold=threshold)

    def explain(self, top_n: int = 10) -> pd.DataFrame:
        if self.model.weights is None:
            raise RuntimeError("Model is not fit.")
        coefficients = pd.DataFrame(
            {
                "feature": self.preprocessor.feature_names,
                "weight": self.model.weights,
                "absolute_weight": np.abs(self.model.weights),
            }
        ).sort_values("absolute_weight", ascending=False)
        return coefficients.head(top_n).reset_index(drop=True)

    def save(self, path: str | Path) -> Path:
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            pickle.dump(self, handle)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        source = Path(path).expanduser().resolve()
        with source.open("rb") as handle:
            return pickle.load(handle)
