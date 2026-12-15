
"""Test setində Baseline, Gemini və sarkazm ablation nəticələrini ölçür.

İstifadə:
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
            f"Test faylında çatışmayan sütunlar: {', '.join(sorted(missing))}"
        )

    df["topics"] = df["topics"].fillna("").apply(
        lambda value: [
            x.strip()
            for x in str(value).split(";")
            if x.strip()
        ]
    )

    return df


def run_model(analyzer, df: pd.DataFrame) -> pd.DataFrame:
    results = analyzer.analyze_bulk(
        df["text"].astype(str).tolist()
    )

    out = df.copy()
    out["pred_sentiment"] = [r["sentiment"] for r in results]
    out["pred_topics"] = [r["topics"] for r in results]
    out["confidence"] = [r["confidence"] for r in results]
    out["is_sarcastic"] = [r["is_sarcastic"] for r in results]
    out["status"] = [r["status"] for r in results]

    return out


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


def compute_metrics(df: pd.DataFrame) -> dict:
    n = len(df)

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

    # Precision, Recall və F1 hər sentiment sinfi üçün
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

    # Sentiment accuracy kateqoriyalar üzrə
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

    # Topic Precision, Recall və F1
    tp_total = 0
    fp_total = 0
    fn_total = 0

    topic_scores = {}

    for topic in TOPICS:
        tp = 0
        fp = 0
        fn = 0

        for true_topics, predicted_topics in zip(
            df["topics"], df["pred_topics"]
        ):
            predicted_topics = predicted_topics or []

            tp += int(
                topic in true_topics and topic in predicted_topics
            )

            fp += int(
                topic not in true_topics and topic in predicted_topics
            )

            fn += int(
                topic in true_topics and topic not in predicted_topics
            )

        topic_scores[topic] = _prf(tp, fp, fn)

        tp_total += tp
        fp_total += fp
        fn_total += fn

    # Topic Micro F1
    topics_micro = _prf(
        tp_total,
        fp_total,
        fn_total,
    )

    # Topic Exact Match
    exact = sum(
        set(true) == set(predicted or [])
        for true, predicted in zip(
            df["topics"], df["pred_topics"]
        )
    )

    topics_exact_match = (
        round(exact / n, 3) if n else 0.0
    )

    # Confidence
    confidence = pd.to_numeric(
        df["confidence"], errors="coerce"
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

    if "is_sarcastic" in df.columns:
        true_sarcasm = (
            df["category"].astype(str).str.lower() == "sarcasm"
        )

        pred_sarcasm = (
            df["is_sarcastic"]
            .fillna(False)
            .astype(bool)
        )

        sarcasm_accuracy = (
            round(
                float((true_sarcasm == pred_sarcasm).mean()),
                3,
            )
            if n
            else 0.0
        )

    return {
        "n": n,
        "errors": int(
            (df["status"] != "ok").sum()
        ) if "status" in df.columns else 0,

        "sentiment_accuracy": (
            round(float(correct.mean()), 3)
            if n
            else 0.0
        ),

        "sentiment_macro_f1": round(
            sum(x["f1"] for x in per_class.values())
            / len(SENTIMENTS),
            3,
        ) if SENTIMENTS else 0.0,

        "per_class": per_class,
        "confusion": confusion,
        "by_category": by_category,

        "topics_micro": topics_micro,
        "topics_per_topic": topic_scores,
        "topics_exact_match": topics_exact_match,

        "sarcasm_accuracy": sarcasm_accuracy,

        "avg_conf_correct": avg_conf_correct,
        "avg_conf_wrong": avg_conf_wrong,
    }


def print_report(name: str, metrics: dict) -> None:
    print(f"\n=== {name} ===")

    print(
        f"Sentiment accuracy : "
        f"{metrics['sentiment_accuracy']:.1%} "
        f"({metrics['n']} nümunə; xəta: {metrics['errors']})"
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
            f"Sarcasm Accuracy   : {sarcasm:.1%}"
        )

    print(
        f"Orta confidence    : "
        f"düzgün={metrics['avg_conf_correct']}; "
        f"səhv={metrics['avg_conf_wrong']}"
    )

    print(
        "Kateqoriya üzrə    :",
        {
            key: (
                f"{value['accuracy']:.0%} "
                f"(n={value['n']})"
            )
            for key, value in metrics["by_category"].items()
        },
    )

    print(
        "Confusion matrix (sətir=əsl, sütun=proqnoz):"
    )

    print(
        pd.DataFrame(metrics["confusion"]).T.to_string()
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

    from src.analyzer import GeminiAnalyzer
    from src.baseline import BaselineAnalyzer

    runs = []

    if args.mode in ("baseline", "all"):
        runs.append(
            (
                "baseline",
                "Baseline (açar sözlər)",
                BaselineAnalyzer,
            )
        )

    if args.mode in ("llm", "all"):
        runs.append(
            (
                "llm",
                "Gemini (sarkazm qaydaları ilə)",
                lambda: GeminiAnalyzer(sarcasm_rules=True),
            )
        )

    if args.mode in ("ablation", "all"):
        runs.append(
            (
                "llm_no_sarcasm",
                "Gemini (sarkazm qaydaları olmadan)",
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

        # Nəticələri CSV formatında saxla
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

        # Səhv proqnozları göstər
        wrong = output[~output["correct"]]

        if not wrong.empty:
            print("\nSəhv edilən nümunələr:")

            for _, row in wrong.iterrows():
                print(
                    f"  [{row['category']}] "
                    f"əsl={row['sentiment']} "
                    f"proqnoz={row['pred_sentiment']} "
                    f"conf={row['confidence']} | "
                    f"{row['text']}"
                )

    # Bütün metrikləri JSON faylına yaz
    metrics_path = RESULTS_DIR / "metrics.json"

    metrics_path.write_text(
        json.dumps(
            all_metrics,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nNəticələr {metrics_path} faylına yazıldı."
    )


if __name__ == "__main__":
    main()
