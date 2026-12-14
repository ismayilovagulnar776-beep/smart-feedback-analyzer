import pandas as pd

from evaluate import compute_metrics


def test_compute_metrics_basic():
    df = pd.DataFrame({
        "sentiment": ["positive", "negative", "neutral", "negative"],
        "topics": [["quality"], ["delivery"], [], ["price"]],
        "pred_sentiment": ["positive", "positive", "neutral", "negative"],
        "pred_topics": [["quality"], ["delivery", "price"], [], []],
        "confidence": [0.9, 0.95, 0.7, 0.8],
        "category": ["az", "sarcasm", "az", "sarcasm"],
        "status": ["ok"] * 4,
    })
    m = compute_metrics(df)
    assert m["sentiment_accuracy"] == 0.75
    assert m["confusion"]["negative"]["positive"] == 1
    assert m["by_category"]["sarcasm"]["accuracy"] == 0.5
    assert m["avg_conf_wrong"] == 0.95
    assert m["topics_per_topic"]["delivery"]["precision"] == 1.0
    assert m["topics_per_topic"]["price"]["recall"] == 0.0
