"""Mətnin təmizlənməsi, yoxlanılması və dilin təyini."""
import html
import re
import unicodedata

MAX_CHARS = 1000

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_HAS_LETTER = re.compile(r"[^\W\d_]")
_CYRILLIC = re.compile(r"[\u0400-\u04FF]")

_FOLD = str.maketrans({
    "ə": "e", "Ə": "e", "ı": "i", "İ": "i", "I": "i",
    "ö": "o", "Ö": "o", "ü": "u", "Ü": "u",
    "ş": "s", "Ş": "s", "ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g",
})

_AZ_WORDS = {
    "cox", "ve", "amma", "mehsul", "qiymet", "catdirilma", "yaxsi", "pis",
    "deyil", "idi", "oldu", "gec", "bir", "bu", "de", "da", "ucun", "kimi",
    "xidmet", "sifaris", "keyfiyyet", "tovsiye", "razi",
}
_EN_WORDS = {
    "the", "and", "is", "was", "it", "very", "good", "bad", "for", "but",
    "not", "this", "with", "my", "to", "of", "you", "great",
}


def fold(text: str) -> str:
    """Kiçik hərfə çevirir və ə,ı,ö,ü,ş,ç,ğ -> e,i,o,u,s,c,g edir.

    Azərbaycanlılar tez-tez diakritiksiz yazır ("catdirilma"), ona görə
    açar söz axtarışında hər iki forma eyni olmalıdır.
    """
    return text.translate(_FOLD).lower()


def clean_text(text) -> str:
    """Rəyi təmizləyir. Durğu işarələri saxlanılır, çünki "!" kimi
    işarələr sarkazm üçün siqnaldır."""
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    text = html.unescape(str(text))
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()


def validate_review(text) -> tuple[str, str | None]:
    """(təmiz_mətn, xəta) qaytarır. Xəta None-dursa mətn analizə hazırdır."""
    cleaned = clean_text(text)
    if not cleaned:
        return "", "Boş mətn"
    if not _HAS_LETTER.search(cleaned):
        return cleaned, "Mətndə hərf yoxdur"
    if len(cleaned) > MAX_CHARS:
        cleaned = cleaned[:MAX_CHARS]
    return cleaned, None


def detect_language(text: str) -> str:
    """Sadə qayda ilə dil: az / en / ru / unknown."""
    if not text:
        return "unknown"
    letters = [c for c in text if c.isalpha()]
    if letters and len(_CYRILLIC.findall(text)) / len(letters) > 0.3:
        return "ru"
    if "ə" in text.lower() or "ı" in text.lower():
        return "az"
    words = re.findall(r"[a-z]+", fold(text))
    az = sum(w in _AZ_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if az == 0 and en == 0:
        return "unknown"
    return "az" if az >= en else "en"
