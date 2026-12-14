"""LLM mock edilir: real API çağırılmır."""
import json

import pytest

from src.analyzer import GeminiAnalyzer, build_system_prompt, parse_response


class FakeAnalyzer(GeminiAnalyzer):
    def __init__(self, responses, **kw):
        super().__init__(client=object(), delay=0, backoff_base=0, **kw)
        self.responses = list(responses)
        self.calls = 0

    def _generate(self, prompt):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def item(i, s="positive", topics=("quality",), conf=0.9, sarc=False):
    return {"id": i, "sentiment": s, "topics": list(topics), "confidence": conf, "is_sarcastic": sarc}


def test_parse_strips_markdown_fences_and_filters_topics():
    raw = '```json\n[{"id":1,"sentiment":"POSITIVE","topics":["Quality","weather"],"confidence":85}]\n```'
    out = parse_response(raw, 1)
    assert out[1].sentiment == "positive"
    assert out[1].topics == ["quality"]  # icazəsiz mövzu atıldı
    assert out[1].confidence == 0.85  # 85 -> 0.85


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_response("salam", 1)
    with pytest.raises(ValueError):
        parse_response('[{"id":1,"sentiment":"happy"}]', 1)  # icazəsiz ton


def test_single_analysis_result_shape():
    a = FakeAnalyzer([[item(1, "neutral", ["delivery", "quality"], 0.82)]])
    r = a.analyze("Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.")
    assert r["sentiment"] == "neutral" and r["topics"] == ["delivery", "quality"]
    assert r["confidence"] == 0.82 and r["status"] == "ok" and r["needs_review"] is False


def test_sarcasm_and_low_confidence_flagged_for_review():
    a = FakeAnalyzer([[item(1, "negative", ["delivery"], 0.7, sarc=True), item(2, "positive", [], 0.4)]])
    r1, r2 = a.analyze_bulk(["Əla, 3 həftəyə gəldi", "ok"])
    assert r1["is_sarcastic"] and r1["needs_review"]
    assert r2["needs_review"]


def test_empty_review_does_not_call_api():
    a = FakeAnalyzer([])
    r = a.analyze("   ")
    assert r["status"] == "error" and a.calls == 0


def test_bulk_one_bad_item_does_not_break_others():
    a = FakeAnalyzer([
        [item(1), {"id": 2, "sentiment": "???"}],  # 2-ci səhvdir
        [item(1, "negative")],                      # tək-tək yenidən yoxlama
    ])
    r = a.analyze_bulk(["bir", "iki"])
    assert [x["status"] for x in r] == ["ok", "ok"]
    assert r[1]["sentiment"] == "negative"


def test_invalid_json_retries_then_reports_error():
    a = FakeAnalyzer(["not json"] * 3)
    r = a.analyze("salam dünya")
    assert r["status"] == "error" and a.calls == 3


def test_api_error_is_reported_not_raised():
    a = FakeAnalyzer([RuntimeError("401 bad key")])
    r = a.analyze("salam dünya")
    assert r["status"] == "error" and "API xətası" in r["error"]


def test_duplicates_and_cache_sent_once():
    a = FakeAnalyzer([[item(1)]])
    r = a.analyze_bulk(["Eyni rəy", "Eyni rəy", "Eyni rəy"])
    assert a.calls == 1 and all(x["status"] == "ok" for x in r)
    a.analyze("Eyni rəy")  # keşdən
    assert a.calls == 1


def test_batches_are_split_by_batch_size():
    a = FakeAnalyzer([[item(1), item(2)], [item(1)]], batch_size=2)
    r = a.analyze_bulk(["a1", "b2", "c3"])
    assert a.calls == 2 and len(r) == 3


def test_ablation_prompt_differs():
    assert "SARCASM RULES" in build_system_prompt(True)
    assert "SARCASM RULES" not in build_system_prompt(False)
