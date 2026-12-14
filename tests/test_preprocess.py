from src.preprocess import clean_text, detect_language, fold, validate_review


def test_clean_removes_urls_html_and_extra_spaces():
    assert clean_text("  Əla   <b>məhsul</b> https://x.az/a  !") == "Əla məhsul !"


def test_clean_handles_none_and_nan():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_validate_rejects_empty_and_symbols_only():
    assert validate_review("   ")[1] == "Boş mətn"
    assert validate_review("!!! 123")[1] == "Mətndə hərf yoxdur"


def test_validate_truncates_long_text():
    cleaned, err = validate_review("a" * 5000)
    assert err is None and len(cleaned) == 1000


def test_fold_removes_azerbaijani_diacritics():
    assert fold("Çatdırılma ƏLA şöyüğ") == "catdirilma ela soyug"


def test_detect_language():
    assert detect_language("Məhsul çox yaxşıdır") == "az"
    assert detect_language("catdirilma cox gec oldu ve mehsul pis idi") == "az"
    assert detect_language("The delivery was very good and fast") == "en"
    assert detect_language("Отличный товар, очень доволен") == "ru"
    assert detect_language("") == "unknown"
