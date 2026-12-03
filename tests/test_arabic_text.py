from arabic_rag.arabic_text import normalize, tokenize


def test_normalize_diacritics_and_letters():
    assert normalize("المُحَاضَرَات") == "المحاضرات"
    assert normalize("أحمد إبراهيم") == "احمد ابراهيم"
    assert normalize("مدرسة") == "مدرسه"


def test_arabic_digits_mapped():
    assert "85" in normalize("٨٥٪")
    assert normalize("٢٫٠٠") == "2.00"


def test_tokenize_drops_stopwords_and_stems_article():
    toks = tokenize("ما هي نسبة الحضور")
    assert "ما" not in toks and "هي" not in toks
    assert "حضور" in toks


def test_english_tokenize():
    assert tokenize("What is the late fee?") == ["late", "fee"]
