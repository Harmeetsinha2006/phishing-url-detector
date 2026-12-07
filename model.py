"""
model.py
--------
Optional Machine Learning phishing URL classifier built with Scikit-learn.

Key ML Engineering & Anti-Leakage Safeguards:
1. URL Deduplication: Exact/canonical duplicates are removed BEFORE splitting so the
   same URL never appears in both training and test sets.
2. Domain-Grouped Splitting (`GroupShuffleSplit`): Splits URLs by `registered_domain`
   so URLs sharing the same domain stay together in either train or test—preventing
   domain-level data leakage.
3. Pipeline Encapsulation: `StandardScaler` + `RandomForestClassifier` are wrapped in
   a `sklearn.pipeline.Pipeline` fit strictly on `X_train` only.
4. Clear Separation: ML predictions are statistical estimates learned from the dataset
   and are always presented separately from rule-based heuristic scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extractor import FEATURE_NAMES, extract_features
from url_analyzer import validate_and_parse_url

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "phishing_urls_sample.csv"


@dataclass
class ModelEvaluationResult:
    """Container for trained ML pipeline, leakage-safe split info, and test metrics."""

    pipeline: Pipeline
    dataset_path: str
    total_rows: int
    valid_rows: int
    deduplicated_rows: int
    unique_domains: int
    train_size: int
    test_size: int
    split_strategy: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    feature_importances: list[tuple[str, float]]
    class_distribution: dict[str, int]


def _normalize_label(raw_label: Any) -> int | None:
    """Map common binary phishing dataset labels (0/1, benign/phishing) to 0 or 1."""
    if pd.isna(raw_label):
        return None
    if isinstance(raw_label, (int, np.integer)):
        return int(raw_label) if raw_label in (0, 1) else None
    text = str(raw_label).strip().lower()
    if text in {"0", "benign", "legitimate", "safe", "good", "clean"}:
        return 0
    if text in {"1", "phishing", "malicious", "bad", "suspicious", "phish"}:
        return 1
    return None


def load_and_featurize_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, int]]:
    """
    Load a CSV dataset (`url`, `label`), deduplicate URLs, and extract features safely.

    Returns:
        (X_df, y_series, groups_series, stats_dict)
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    lowered_cols = {col.strip().lower(): col for col in df.columns}
    if "url" not in lowered_cols or "label" not in lowered_cols:
        raise ValueError("Dataset CSV must contain 'url' and 'label' columns.")

    url_col = lowered_cols["url"]
    label_col = lowered_cols["label"]
    total_rows = len(df)

    records: list[dict[str, float]] = []
    labels: list[int] = []
    domains: list[str] = []
    seen_urls: set[str] = set()
    valid_rows = 0

    for raw_url, raw_label in zip(df[url_col], df[label_col]):
        label = _normalize_label(raw_label)
        if label is None or not isinstance(raw_url, str):
            continue

        try:
            parsed = validate_and_parse_url(raw_url)
        except (ValueError, TypeError):
            continue

        valid_rows += 1
        canonical_key = parsed.normalized_url.lower()
        if canonical_key in seen_urls:
            continue
        seen_urls.add(canonical_key)

        features = extract_features(parsed)
        records.append(features.to_ml_dict())
        labels.append(label)
        domains.append(parsed.registered_domain or parsed.hostname)

    if len(records) < 20:
        raise ValueError("Dataset contains too few valid unique URLs for training (need >= 20).")

    x_df = pd.DataFrame(records, columns=list(FEATURE_NAMES))
    y_series = pd.Series(labels, name="label")
    groups_series = pd.Series(domains, name="registered_domain")

    stats = {
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "deduplicated_rows": len(x_df),
        "unique_domains": int(groups_series.nunique()),
    }
    return x_df, y_series, groups_series, stats


def train_phishing_model(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ModelEvaluationResult:
    """
    Train and evaluate a Random Forest classifier with strict data-leakage prevention.

    Beginner-friendly explanation:
    1. Load and deduplicate URLs so identical examples cannot leak across train/test.
    2. Split by `registered_domain` (`GroupShuffleSplit`) so all URLs from the same
       website stay on one side of the split.
    3. Fit `StandardScaler` + `RandomForestClassifier` ONLY on `X_train`.
    4. Evaluate Accuracy, Precision, Recall, and F1-score on the unseen test set.
    """
    x_df, y_series, groups_series, stats = load_and_featurize_dataset(dataset_path)

    if y_series.nunique() < 2:
        raise ValueError("Dataset must contain both Benign (0) and Phishing (1) classes.")

    # Prefer domain-grouped split to prevent domain leakage across train and test sets.
    use_group_split = groups_series.nunique() >= 5
    if use_group_split:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(x_df, y_series, groups=groups_series))
        # Ensure both classes are present in both train and test splits; retry seeds if needed.
        if y_series.iloc[train_idx].nunique() < 2 or y_series.iloc[test_idx].nunique() < 2:
            use_group_split = False

    if use_group_split:
        split_strategy = "Domain-Grouped Split (GroupShuffleSplit by registered_domain)"
    else:
        splitter_strat = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(splitter_strat.split(x_df, y_series))
        split_strategy = "Deduplicated Stratified Split (StratifiedShuffleSplit)"

    x_train, x_test = x_df.iloc[train_idx], x_df.iloc[test_idx]
    y_train, y_test = y_series.iloc[train_idx], y_series.iloc[test_idx]

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    clf = pipeline.named_steps["classifier"]
    importances = sorted(
        zip(FEATURE_NAMES, [float(val) for val in clf.feature_importances_]),
        key=lambda item: item[1],
        reverse=True,
    )

    class_distribution = {
        "Benign (0)": int((y_series == 0).sum()),
        "Phishing (1)": int((y_series == 1).sum()),
    }

    return ModelEvaluationResult(
        pipeline=pipeline,
        dataset_path=str(dataset_path),
        total_rows=stats["total_rows"],
        valid_rows=stats["valid_rows"],
        deduplicated_rows=stats["deduplicated_rows"],
        unique_domains=stats["unique_domains"],
        train_size=len(x_train),
        test_size=len(x_test),
        split_strategy=split_strategy,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1_score=round(f1, 4),
        confusion_matrix=cm,
        feature_importances=importances,
        class_distribution=class_distribution,
    )


def predict_url_ml(raw_url: str, pipeline: Pipeline) -> dict[str, Any]:
    """
    Run the trained Scikit-learn pipeline on a single URL string.

    Returns a dictionary containing predicted class, probability percentage,
    and an explicit note distinguishing ML prediction from rule-based heuristics.
    """
    parsed = validate_and_parse_url(raw_url)
    features = extract_features(parsed)
    feature_row = pd.DataFrame([features.to_ml_dict()], columns=list(FEATURE_NAMES))

    pred_class = int(pipeline.predict(feature_row)[0])
    proba = pipeline.predict_proba(feature_row)[0]
    classes = list(pipeline.named_steps["classifier"].classes_)
    phish_idx = classes.index(1) if 1 in classes else 0
    phishing_prob = float(proba[phish_idx]) * 100.0
    benign_prob = 100.0 - phishing_prob

    return {
        "predicted_class": pred_class,
        "prediction_label": "Phishing" if pred_class == 1 else "Benign",
        "phishing_probability": round(phishing_prob, 1),
        "benign_probability": round(benign_prob, 1),
        "note": (
            "Statistical ML prediction trained on static URL lexical features; "
            "distinct from the rule-based heuristic score."
        ),
    }
