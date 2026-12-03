"""Arabic-aware text normalisation and tokenisation (works for English too)."""
import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")

STOPWORDS = {
    # Arabic
    "في", "من", "الى", "على", "عن", "هو", "هي", "ما", "ماذا", "هل", "كم", "متى", "كيف",
    "كل", "ان", "او", "ثم", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "كان", "يكون",
    "مع", "بين", "قبل", "بعد", "لا", "الا", "اذا",
    # English
    "the", "a", "an", "of", "to", "in", "on", "for", "is", "are", "what", "when", "how",
    "much", "many", "can", "i", "do", "does", "and", "or", "with", "be", "by", "at", "it",
}


def normalize(text: str) -> str:
    """Unicode-normalise, strip diacritics/tatweel, unify alef/yaa/taa-marbuta, map digits."""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text).replace("\u0640", "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text.translate(_DIGITS)


def _light_stem(token: str) -> str:
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            return token[len(p):]
    return token


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\w+", normalize(text).lower())
    return [_light_stem(t) for t in tokens if t not in STOPWORDS]
