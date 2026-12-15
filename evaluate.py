
"""Evaluate Baseline, Gemini and sarcasm ablation models.

Usage:
    python evaluate.py
    python evaluate.py --mode llm
    python evaluate.py --mode ablation
    python evaluate.py --mode baseline
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.schemas import SENTIMENTS, TOPICS


RESULTS_DIR = Path("results")


def load_test_set(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"text", "sentiment", "topics", "category"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in test dataset: {', '.join(sorted(missing))}"
        )

    df["topics"] = df["topics"].fillna("").apply(
        lambda value: [
            item.strip()
            for item in str(value).split(";")
            if item.strip()
        ]
    )

    return df


def run_model(analyzer, df: pd.DataFrame) -> pd.DataFrame:
    results = analyzer.analyze_bulk(
        df["text"].astype(str).tolist()
    )

    if len(results) != len(df):
        raise ValueError(
            "Number of model predictions does not match test samples."
        )

    output = df.copy()

    output["pred_sentiment"] = [
        result["sentiment"] for result in results
    ]

    output["pred_topics"] = [
        result["topics"] for result in results
    ]

    output["confidence"] = [
        result["confidence"] for result in results
    ]

    output["is_sarcastic"] = [
        result["is_sarcastic"] for result in results
    ]

    output["status"] = [
        result["status"] for result in results
    ]

    return output


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def _to_bool(value) -> bool:
    """Convert common boolean representations safely."""
    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def compute_metrics(df: pd.DataFrame) -> dict:
    n = len(df)

    if n == 0:
        raise ValueError("Test dataset is empty.")

    correct = df["sentiment"] == df["pred_sentiment"]

    # Sentiment confusion matrix
    confusion = {
        true: {
            pred: int(
                (
                    (df["sentiment"] == true)
                    & (df["pred_sentiment"] == pred)
                ).sum()
            )
            for pred in SENTIMENTS
        }
        for true in SENTIMENTS
    }

    # Sentiment Precision, Recall and F1
    per_class = {}

    for sentiment in SENTIMENTS:
        tp = int(
            (
                (df["sentiment"] == sentiment)
                & (df["pred_sentiment"] == sentiment)
            ).sum()
        )

        fp = int(
            (
                (df["sentiment"] != sentiment)
                & (df["pred_sentiment"] == sentiment)
            ).sum()
        )

        fn = int(
            (
                (df["sentiment"] == sentiment)
                & (df["pred_sentiment"] != sentiment)
            ).sum()
        )

        per_class[sentiment] = _prf(tp, fp, fn)

    # Macro F1
    macro_f1 = round(
        sum(score["f1"] for score in per_class.values())
        / len(SENTIMENTS),
        3,
    )

    # Accuracy by category
    by_category = {
        str(category): {
            "n": int(len(group)),
            "accuracy": round(
                float(
                    (
                        group["sentiment"]
                        == group["pred_sentiment"]
                    ).mean()
                ),
                3,
            ),
        }
        for category, group in df.groupby("category")
    }

    # Topic metrics
    tp_total = 0
    fp_total = 0
    fn_total = 0

    topic_scores = {}

    for topic in TOPICS:
        tp = fp = fn = 0

        for true_topics, predicted_topics in zip(
            df["topics"], df["pred_topics"]
        ):
            true_set = set(true_topics or [])
            predicted_set = set(predicted_topics or [])

            tp += int(
                topic in true_set and topic in predicted_set
            )

            fp += int(
                topic not in true_set and topic in predicted_set
            )

            fn += int(
                topic in true_set and topic not in predicted_set
            )

        topic_scores[topic] = _prf(tp, fp, fn)

        tp_total += tp
        fp_total += fp
        fn_total += fn

    topics_micro = _prf(
        tp_total,
        fp_total,
        fn_total,
    )

    # Topic Exact Match
    exact = sum(
        set(true or []) == set(predicted or [])
        for true, predicted in zip(
            df["topics"], df["pred_topics"]
        )
    )

    topics_exact_match = round(exact / n, 3)

    # Confidence metrics
    confidence = pd.to_numeric(
        df["confidence"],
        errors="coerce",
    )

    avg_conf_correct = (
        round(float(confidence[correct].mean()), 3)
        if correct.any()
        else None
    )

    avg_conf_wrong = (
        round(float(confidence[~correct].mean()), 3)
        if (~correct).any()
        else None
    )

    # Sarcasm Accuracy
    sarcasm_accuracy = None
    sarcasm_samples = 0

    if "is_sarcastic" in df.columns:
        true_sarcasm = (
            df["category"].astype(str).str.lower() == "sarcasm"
        )

        predicted_sarcasm = df["is_sarcastic"].apply(_to_bool)

        sarcasm_accuracy = round(
            float(
                (true_sarcasm == predicted_sarcasm).mean()
            ),
            3,
        )

        sarcasm_samples = n

    return {
        "n": n,
        "errors": (
            int((df["status"] != "ok").sum())
            if "status" in df.columns
            else 0
        ),

        "sentiment_accuracy": round(
            float(correct.mean()), 3
        ),

        "sentiment_macro_f1": macro_f1,

        "per_class": per_class,
        "confusion": confusion,
        "by_category": by_category,

        "topics_micro": topics_micro,
        "topics_per_topic": topic_scores,
        "topics_exact_match": topics_exact_match,

        "sarcasm_accuracy": sarcasm_accuracy,
        "sarcasm_samples": sarcasm_samples,

        "avg_conf_correct": avg_conf_correct,
        "avg_conf_wrong": avg_conf_wrong,
    }


def print_report(name: str, metrics: dict) -> None:
    print(f"\n=== {name} ===")

    print(
        f"Sentiment Accuracy : "
        f"{metrics['sentiment_accuracy']:.1%} "
        f"({metrics['n']} samples; errors: {metrics['errors']})"
    )

    print(
        f"Sentiment Macro F1 : "
        f"{metrics['sentiment_macro_f1']:.3f}"
    )

    topic = metrics["topics_micro"]

    print(
        f"Topic Micro P/R/F1 : "
        f"{topic['precision']} / "
        f"{topic['recall']} / "
        f"{topic['f1']}"
    )

    print(
        f"Topic Exact Match  : "
        f"{metrics['topics_exact_match']:.1%}"
    )

    sarcasm = metrics.get("sarcasm_accuracy")

    if sarcasm is not None:
        print(
            f"Sarcasm Accuracy   : "
            f"{sarcasm:.1%} "
            f"({metrics['sarcasm_samples']} samples)"
        )

    print(
        f"Average Confidence : "
        f"correct={metrics['avg_conf_correct']}; "
        f"wrong={metrics['avg_conf_wrong']}"
    )

    print("Accuracy by category:")

    for category, values in metrics["by_category"].items():
        print(
            f"  {category}: "
            f"{values['accuracy']:.1%} "
            f"(n={values['n']})"
        )

    print("\nConfusion Matrix (rows=actual, columns=predicted):")

    print(
        pd.DataFrame(metrics["confusion"]).T.to_string()
    )


def save_ground_truth(df: pd.DataFrame) -> None:
    """Save original human-labeled test data separately."""
    ground_truth = df.copy()

    ground_truth["topics"] = ground_truth["topics"].apply(
        lambda values: ";".join(values)
    )

    ground_truth = ground_truth.rename(
        columns={
            "sentiment": "ground_truth_sentiment",
            "topics": "ground_truth_topics",
            "category": "sample_category",
        }
    )

    ground_truth.to_csv(
        RESULTS_DIR / "ground_truth.csv",
        index=False,
        encoding="utf-8-sig",
    )


def save_predictions(
    predictions: pd.DataFrame,
    key: str,
) -> None:
    output = predictions.copy()

    output["topics"] = output["topics"].apply(
        lambda values: ";".join(values)
    )

    output["pred_topics"] = output["pred_topics"].apply(
        lambda values: ";".join(values or [])
    )

    output["correct"] = (
        output["sentiment"] == output["pred_sentiment"]
    )

    output.to_csv(
        RESULTS_DIR / f"predictions_{key}.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    load_dotenv()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["llm", "baseline", "ablation", "all"],
        default="all",
    )

    parser.add_argument(
        "--data",
        default="data/test_set.csv",
    )

    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    test_df = load_test_set(args.data)

    # Save Ground Truth before running models
    save_ground_truth(test_df)

    from src.analyzer import GeminiAnalyzer
    from src.baseline import BaselineAnalyzer

    runs = []

    if args.mode in ("baseline", "all"):
        runs.append(
            (
                "baseline",
                "Baseline (keyword-based)",
                BaselineAnalyzer,
            )
        )

    if args.mode in ("llm", "all"):
        runs.append(
            (
                "llm",
                "Gemini (with sarcasm rules)",
                lambda: GeminiAnalyzer(sarcasm_rules=True),
            )
        )

    if args.mode in ("ablation", "all"):
        runs.append(
            (
                "llm_no_sarcasm",
                "Gemini (without sarcasm rules)",
                lambda: GeminiAnalyzer(sarcasm_rules=False),
            )
        )

    all_metrics = {}

    for key, name, factory in runs:
        analyzer = factory()

        predictions = run_model(
            analyzer,
            test_df,
        )

        metrics = compute_metrics(predictions)

        print_report(name, metrics)

        all_metrics[key] = metrics

        save_predictions(predictions, key)

        wrong = predictions[
            predictions["sentiment"]
            != predictions["pred_sentiment"]
        ]

        if not wrong.empty:
            print("\nIncorrect sentiment predictions:")

            for _, row in wrong.iterrows():
                print(
                    f"  [{row['category']}] "
                    f"actual={row['sentiment']} "
                    f"predicted={row['pred_sentiment']} "
                    f"confidence={row['confidence']} | "
                    f"{row['text']}"
                )

    metrics_path = RESULTS_DIR / "metrics.json"

    metrics_path.write_text(
        json.dumps(
            all_metrics,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nResults saved to {metrics_path}")
    print(
        f"Ground Truth saved to "
        f"{RESULTS_DIR / 'ground_truth.csv'}"
    )


if __name__ == "__main__":
    main()
