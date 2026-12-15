from src.stats import summarize


def _r(sentiment, topics, conf=0.9, sarcastic=False, status="ok"):
    return {"sentiment": sentiment, "topics": topics, "confidence": conf,
            "is_sarcastic": sarcastic, "needs_review": sarcastic or conf < 0.6, "status": status}


def test_summarize_counts_and_percentages():
    results = [
        _r("positive", ["quality"]), _r("positive", ["quality", "price"]),
        _r("negative", ["delivery"], conf=0.5), _r("neutral", []),
        _r(None, [], conf=0.0, status="error"),
    ]
    s = summarize(results)
    assert s["total"] == 5 and s["analyzed"] == 4 and s["errors"] == 1
    assert s["sentiment"]["positive"] == {"count": 2, "percent": 50.0}
    assert s["sentiment"]["negative"]["percent"] == 25.0
    assert s["topics"]["quality"] == 2
    assert s["topic_sentiment"]["quality"]["positive"] == 2
    assert s["topic_sentiment"]["delivery"]["negative"] == 1
    assert s["top_topic"] == {"topic": "quality", "count": 2}
    assert s["needs_review_count"] == 1


def test_summarize_empty():
    s = summarize([])
    assert s["total"] == 0 and s["top_topic"] is None and s["avg_confidence"] == 0.0
