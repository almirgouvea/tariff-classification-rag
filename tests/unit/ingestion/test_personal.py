import pytest

from tariff_classifier.ingestion.personal import personal_data_hits


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("as explained by Mr. Doe in a call", "honorific_name"),
        ("samples sent by Ms Roe", "honorific_name"),
        ("Mrs. Smith confirmed", "honorific_name"),
        ("Dr. Example stated", "honorific_name"),
        ("contact Miss Sample", "honorific_name"),
        ("write to pat.example@cbp.dhs.gov today", "email"),
        ("call (646) 733-3000 for details", "phone"),
        ("call 646-733-3000", "phone"),
        ("Springfield, IL 62701", "address"),
        ("Springfield, IL 62701-1234", "address"),
        ("100 Main Street, Suite 200", "address"),
        ("P.O. Box 12", "address"),
    ],
)
def test_detects_each_kind(text: str, kind: str) -> None:
    assert [hit.kind for hit in personal_data_hits(text)] == [kind]


@pytest.mark.parametrize(
    "text",
    [
        "The applicable subheading will be 8504.40.9580, HTSUS.",
        "Rated at 120 V, 60 Hz, 1500 W; measures 12 by 8 inches.",
        "In your letter dated January 9, 2025, you requested a ruling.",
        "Protest No. 3701-92-1000027 was filed.",
        "[requester] markets the charger under its own brand.",
        "The MS-2000 model and the DR series are included.",
        "See NY 81234, NY 812345 and HQ 95602 for similar goods.",
    ],
)
def test_ignores_product_and_legal_text(text: str) -> None:
    assert personal_data_hits(text) == []


def test_known_false_positive_brand_with_honorific_is_refused() -> None:
    assert [h.kind for h in personal_data_hits("Dr. Martens boots")] == ["honorific_name"]


def test_hits_come_in_text_order_with_a_short_snippet() -> None:
    hits = personal_data_hits("Ask Mr. Doe at doe@example.com about it.")
    assert [h.kind for h in hits] == ["honorific_name", "email"]
    assert all(len(h.snippet) <= 80 for h in hits)
    assert "Mr. Doe" in hits[0].snippet
