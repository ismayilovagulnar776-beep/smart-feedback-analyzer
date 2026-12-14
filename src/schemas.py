"""Verilənlərin sxemi: modelin cavabı burada yoxlanılır (Pydantic)."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator

SENTIMENTS = ("positive", "neutral", "negative")
TOPICS = ("price", "service", "quality", "delivery")

SENTIMENT_LABELS_AZ = {"positive": "Müsbət", "neutral": "Neytral", "negative": "Mənfi"}
TOPIC_LABELS_AZ = {
    "price": "Qiymət",
    "service": "Xidmət",
    "quality": "Keyfiyyət",
    "delivery": "Çatdırılma",
}

Sentiment = Literal["positive", "neutral", "negative"]


class LLMItem(BaseModel):
    """Bir rəy üçün modelin qaytardığı nəticə."""

    model_config = ConfigDict(extra="ignore")

    id: Optional[int] = None
    sentiment: Sentiment
    topics: list[str] = []
    confidence: float = 0.5
    is_sarcastic: bool = False

    @field_validator("sentiment", mode="before")
    @classmethod
    def _norm_sentiment(cls, v):
        return str(v).strip().lower()

    @field_validator("topics", mode="before")
    @classmethod
    def _norm_topics(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        out: list[str] = []
        for t in v:
            t = str(t).strip().lower()
            if t in TOPICS and t not in out:  # yalnız 4 icazəli mövzu
                out.append(t)
        return out

    @field_validator("confidence", mode="before")
    @classmethod
    def _norm_conf(cls, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.5
        if v > 1:  # model 85 yazarsa 0.85-ə çevir
            v = v / 100
        return min(max(v, 0.0), 1.0)
