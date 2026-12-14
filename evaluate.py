"""Modelin dəqiqliyini data/test_set.csv üzərində yoxlayır.

İstifadə:
    python evaluate.py                 # LLM + baseline + sarkazm ablation
    python evaluate.py --mode llm
    python evaluate.py --mode baseline # API açarı lazım deyil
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
    df["topics"] = df["topics"].fillna("").apply(lambda s: [t for t in str(s).split(";") if t])
    return df


def run_model(analyzer, df: pd.DataFrame) -> pd.DataFrame:
    results = analyzer.analyze_bulk(df["text"].tolist())
    out = df.copy()
    out["pred_sentiment"] = [r["sentiment"] for r in results]
    out["pred_topics"] = [r["topics"] for r in results]
    out["confidence"] = [r["confidence"] for r in results]
    out["is_sarcastic"] = [r["is_sarcastic"] for r in results]
    out["status"] = [r["status"] for r in results]
    return out


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def compute_metrics(df: pd.DataFrame) -> dict:
    """df sütunları: sentiment, topics, pred_sentiment, pred_topics, confidence, category, status."""
    n = len(df)
    correct = df["sentiment"] == df["pred_sentiment"]

    confusion = {
        t: {p: int(((df["sentiment"] == t) & (df["pred_sentiment"] == p)).sum()) for p in SENTIMENTS}
        for t in SENTIMENTS
    }
    per_class = {}
    for s in SENTIMENTS:
        tp = int(((df["sentiment"] == s) & (df["pred_sentiment"] == s)).sum())
        fp = int(((df["sentiment"] != s) & (df["pred_sentiment"] == s)).sum())
        fn = int(((df["sentiment"] == s) & (df["pred_sentiment"] != s)).sum())
        per_class[s] = _prf(tp, fp, fn)

    by_category = {
        cat: {"n": int(len(g)), "accuracy": round(float((g["sentiment"] == g["pred_sentiment"]).mean()), 3)}
        for cat, g in df.groupby("category")
    }

    tp_all = fp_all = fn_all = 0
    topic_scores = {}
    for t in TOPICS:
        tp = fp = fn = 0
        for true, pred in zip(df["topics"], df["pred_topics"]):
            pred = pred or []
            tp += (t in true) and (t in pred)
            fp += (t not in true) and (t in pred)
            fn += (t in true) and (t not in pred)
        topic_scores[t] = _prf(tp, fp, fn)
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn

    exact = sum(set(a) == set(b or []) for a, b in zip(df["topics"], df["pred_topics"]))

    conf = df["confidence"].astype(float)
    return {
        "n": n,
        "errors": int((df["status"] != "ok").sum()),
        "sentiment_accuracy": round(float(correct.mean()), 3) if n else 0.0,
        "sentiment_macro_f1": round(sum(v["f1"] for v in per_class.values()) / 3, 3),
        "per_class": per_class,
        "confusion": confusion,
        "by_category": by_category,
        "topics_micro": _prf(tp_all, fp_all, fn_all),
        "topics_per_topic": topic_scores,
        "topics_exact_match": round(exact / n, 3) if n else 0.0,
        "avg_conf_correct": round(float(conf[correct].mean()), 3) if correct.any() else None,
        "avg_conf_wrong": round(float(conf[~correct].mean()), 3) if (~correct).any() else None,
    }


def print_report(name: str, m: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"Sentiment accuracy : {m['sentiment_accuracy']:.1%} ({m['n']} nümunə, xəta: {m['errors']})")
    print(f"Macro F1           : {m['sentiment_macro_f1']:.3f}")
    print(f"Mövzu (micro) P/R/F1: {m['topics_micro']['precision']} / {m['topics_micro']['recall']} / {m['topics_micro']['f1']}")
    print(f"Mövzu tam uyğunluq : {m['topics_exact_match']:.1%}")
    print(f"Orta confidence    : düzgün={m['avg_conf_correct']}  səhv={m['avg_conf_wrong']}")
    print("Kateqoriya üzrə    :", {k: f"{v['accuracy']:.0%} (n={v['n']})" for k, v in m["by_category"].items()})
    print("Confusion matrix (sətir=əsl, sütun=proqnoz):")
    print(pd.DataFrame(m["confusion"]).T.to_string())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["llm", "baseline", "ablation", "all"], default="all")
    ap.add_argument("--data", default="data/test_set.csv")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_test_set(args.data)

    runs = []  # (açar, ad, analyzer_fabriki)
    if args.mode in ("baseline", "all"):
        from src.baseline import BaselineAnalyzer
        runs.append(("baseline", "Baseline (açar sözlər)", BaselineAnalyzer))
    if args.mode in ("llm", "all"):
        from src.analyzer import GeminiAnalyzer
        runs.append(("llm", "Gemini (sarkazm qaydaları ilə)", lambda: GeminiAnalyzer(sarcasm_rules=True)))
    if args.mode in ("ablation", "all"):
        from src.analyzer import GeminiAnalyzer
        runs.append(("llm_no_sarcasm", "Gemini (sarkazm qaydaları OLMADAN)", lambda: GeminiAnalyzer(sarcasm_rules=False)))

    metrics_path = RESULTS_DIR / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    for key, name, make in runs:
        pred = run_model(make(), df)
        m = compute_metrics(pred)
        print_report(name, m)
        all_metrics[key] = m

        out = pred.copy()
        out["topics"] = out["topics"].apply(";".join)
        out["pred_topics"] = out["pred_topics"].apply(";".join)
        out["correct"] = out["sentiment"] == out["pred_sentiment"]
        out.to_csv(RESULTS_DIR / f"predictions_{key}.csv", index=False, encoding="utf-8-sig")

        wrong = out[~out["correct"]]
        if len(wrong):
            print("\nSəhv edilənlər:")
            for _, r in wrong.iterrows():
                print(f"  [{r['category']}] əsl={r['sentiment']} proqnoz={r['pred_sentiment']} conf={r['confidence']} | {r['text']}")

    metrics_path.write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nNəticələr {metrics_path} faylına yazıldı.")


if __name__ == "__main__":
    main()
