from arabic_rag.chunking import chunk_text, load_documents


def test_chunks_respect_max_chars_roughly():
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_text(text, "doc.txt", max_chars=120, overlap_sents=1)
    assert len(chunks) > 3
    assert all(len(c.text) < 120 + 40 for c in chunks)


def test_overlap_repeats_last_sentence():
    text = "One is here. Two is here. Three is here. Four is here."
    chunks = chunk_text(text, "d", max_chars=30, overlap_sents=1)
    assert chunks[0].text.split(". ")[-1].rstrip(".") in chunks[1].text


def test_chunk_ids_unique():
    chunks = load_documents("data/docs")
    assert len({c.id for c in chunks}) == len(chunks)
