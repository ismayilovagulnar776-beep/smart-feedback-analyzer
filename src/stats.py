"""Toplu nəticələr üzrə ümumi statistika."""
from collections import Counter

from .schemas import SENTIMENTS, TOPICS


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r.get("status") == "ok"]
    n = len(ok)

    sent_counts = Counter(r["sentiment"] for r in ok)
    sentiment = {
        s: {"count": sent_counts.get(s, 0), "percent": round(100 * sent_counts.get(s, 0) / n, 1) if n else 0.0}
        for s in SENTIMENTS
    }

    topic_counts = Counter(t for r in ok for t in r["topics"])
    topics = {t: topic_counts.get(t, 0) for t in TOPICS}
    top_topic = None
    if topic_counts:
        name, count = topic_counts.most_common(1)[0]
        top_topic = {"topic": name, "count": count}

    topic_sentiment = {t: {s: 0 for s in SENTIMENTS} for t in TOPICS}
    for r in ok:
        for t in r["topics"]:
            if t in topic_sentiment:
                topic_sentiment[t][r["sentiment"]] += 1

    return {
        "total": len(results),
        "analyzed": n,
        "errors": len(results) - n,
        "sentiment": sentiment,
        "topics": topics,
        "topic_sentiment": topic_sentiment,
        "top_topic": top_topic,
        "avg_confidence": round(sum(r["confidence"] for r in ok) / n, 3) if n else 0.0,
        "sarcastic_count": sum(1 for r in ok if r.get("is_sarcastic")),
        "needs_review_count": sum(1 for r in ok if r.get("needs_review")),
    }
