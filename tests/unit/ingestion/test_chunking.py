from datetime import date

from tariff_classifier.ingestion.chunking import estimate_tokens, ruling_chunks
from tariff_classifier.ingestion.rulings import RulingSections

SECTIONS = RulingSections(
    subject="The tariff classification of a desk charger from China",
    description=("The merchandise under consideration is a desk charger.",),
    analysis=("GRI 1 provides that classification is determined by the headings.",),
    holding=("The applicable subheading will be 8504.40.9580, HTSUS.",),
    recognized=True,
)


def test_tokens_are_estimated_at_four_characters_each() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_header_is_exact() -> None:
    chunks = ruling_chunks("N300001", date(2025, 5, 2), SECTIONS, codes_current=True)
    assert chunks[0].text == (
        "Ruling N300001 (2025-05-02). Subject: The tariff classification of a desk charger "
        "from China. Section: description.\n\n"
        "The merchandise under consideration is a desk charger."
    )
    assert chunks[0].tokens == estimate_tokens(chunks[0].text)


def test_changed_code_adds_the_note() -> None:
    chunks = ruling_chunks("N300001", date(2025, 5, 2), SECTIONS, codes_current=False)
    assert all(" Note: code no longer in the current HTS.\n\n" in c.text for c in chunks)


def test_sections_in_order_and_positions_numbered() -> None:
    chunks = ruling_chunks("N300001", date(2025, 5, 2), SECTIONS, codes_current=True)
    assert [c.section for c in chunks] == ["description", "analysis", "holding"]
    assert [c.position for c in chunks] == [0, 1, 2]


def test_long_section_is_grouped_by_whole_units() -> None:
    units = tuple(f"Paragraph {i}. " + "x" * 400 for i in range(10))
    sections = SECTIONS.model_copy(update={"description": units})
    chunks = ruling_chunks("N1", date(2025, 1, 1), sections, codes_current=True, max_tokens=300)
    description = [c for c in chunks if c.section == "description"]
    assert len(description) > 1
    assert all(c.tokens <= 300 for c in description)
    assert "".join(c.text for c in description).count("Paragraph ") == 10
    assert all("\n\nParagraph" in c.text for c in description)


def test_a_unit_over_the_limit_is_split_at_sentences() -> None:
    long_unit = " ".join(f"Sentence number {i} is about the charger." for i in range(200))
    sections = SECTIONS.model_copy(update={"description": (long_unit,)})
    chunks = ruling_chunks("N1", date(2025, 1, 1), sections, codes_current=True, max_tokens=300)
    description = [c for c in chunks if c.section == "description"]
    assert len(description) > 1
    assert all(c.tokens <= 300 for c in description)
    assert sum(c.text.count("Sentence number") for c in description) == 200


def test_empty_section_yields_no_chunk() -> None:
    sections = SECTIONS.model_copy(update={"analysis": ()})
    chunks = ruling_chunks("N1", date(2025, 1, 1), sections, codes_current=True)
    assert "analysis" not in {c.section for c in chunks}
