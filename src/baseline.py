"""Sadə baseline: açar söz qaydaları (model deyil).

Məqsəd: LLM-in niyə lazım olduğunu eyni test setində rəqəmlə göstərmək.
Mətn "fold" edilir (diakritiksiz), ona görə həm "çatdırılma", həm "catdirilma" işləyir.
"""
from .preprocess import fold, validate_review
from .analyzer import error_result

POS = [
    "yaxsi", "ela", "super", "mukemmel", "keyfiyyetli", "tovsiye", "razi", "memnun",
    "gozel", "sevdim", "suretli", "ucuz", "elverisli", "good", "great", "excellent",
    "love", "perfect", "amazing", "fast", "worth", "recommend", "nice", "best", "happy",
]
NEG = [
    "pis", "xarab", "qirig", "bahali", "gec", "zeif", "mayus", "dehset", "narazi",
    "pesman", "yaramaz", "problem", "bad", "terrible", "worst", "awful", "broken",
    "damaged", "late", "slow", "expensive", "disappoint", "poor", "waste", "ignored",
]
TOPIC_WORDS = {
    "price": ["qiymet", "bahali", "ucuz", "pul", "deyer", "endirim", "elverisli", "price", "expensive", "cheap", "cost", "worth"],
    "service": ["xidmet", "satici", "musteri", "destek", "cavab", "support", "service", "seller", "staff", "refund"],
    "quality": ["keyfiyyet", "material", "xarab", "qirig", "performans", "quality", "broken", "defect"],
    "delivery": ["catdir", "sifaris", "gec", "kuryer", "cargo", "shipping", "delivery", "arrived", "courier", "package"],
}


def _count(tokens: list[str], stems: list[str]) -> int:
    return sum(any(t.startswith(s) for s in stems) for t in tokens)


class BaselineAnalyzer:
    name = "Baseline (açar sözlər)"
    sarcasm_rules = False
    model = "keyword-rules"

    def analyze(self, review) -> dict:
        cleaned, err = validate_review(review)
        original = "" if review is None else str(review)
        if err:
            return error_result(original, err)

        tokens = fold(cleaned).replace("!", " ").replace(",", " ").replace(".", " ").split()
        pos, neg = _count(tokens, POS), _count(tokens, NEG)
        if pos > neg:
            sentiment = "positive"
        elif neg > pos:
            sentiment = "negative"
        else:
            sentiment = "neutral"  # bərabər və ya heç nə tapılmadı
        topics = [t for t, words in TOPIC_WORDS.items() if _count(tokens, words)]
        total = pos + neg
        confidence = round(0.5 + 0.5 * abs(pos - neg) / total, 2) if total else 0.34
        return {
            "text": original,
            "sentiment": sentiment,
            "topics": topics,
            "confidence": confidence,
            "is_sarcastic": False,
            "needs_review": confidence < 0.6,
            "language": "n/a",
            "status": "ok",
            "error": None,
        }

    def analyze_bulk(self, reviews, progress=None) -> list[dict]:
        out = []
        for i, r in enumerate(reviews, start=1):
            out.append(self.analyze(r))
            if progress:
                progress(i, len(reviews))
        return out
