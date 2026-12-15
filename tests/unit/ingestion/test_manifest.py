from tariff_classifier.ingestion.manifest import CHUNKING_CODE, chunking_code_sha256


def test_index_hash_covers_every_file_that_shapes_chunk_text() -> None:
    assert set(CHUNKING_CODE) >= {
        ("tariff_classifier.ingestion", "rulings.py"),
        ("tariff_classifier.ingestion", "chunking.py"),
        ("tariff_classifier.ingestion", "windows.py"),
        ("tariff_classifier.ingestion", "hts_lines.py"),
        ("tariff_classifier.ingestion", "personal.py"),
        ("tariff_classifier.ingestion", "corpus.py"),
        ("tariff_classifier.evalset", "redact.py"),
        ("tariff_classifier", "tokens.py"),
    }
    assert len(chunking_code_sha256()) == 64
