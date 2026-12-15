"""Synthetic ruling letters for the ingestion tests. Invented names and addresses only."""

from tests.unit.evalset.texts import DEFAULT_DESCRIPTION, DEFAULT_REASONING, ruling_text

__all__ = [
    "CONTACT_AND_301",
    "DEFAULT_DESCRIPTION",
    "DEFAULT_REASONING",
    "GLUED_GREETING",
    "GRI_PARAGRAPH",
    "MULTI_PRODUCT",
    "NO_HOLDING",
    "letter",
]

GRI_PARAGRAPH = (
    "Classification of merchandise under the HTSUS is in accordance with the General Rules "
    "of Interpretation (GRI). GRI 1 provides that classification shall be determined "
    "according to the terms of the headings of the tariff schedule."
)

CONTACT_AND_301 = "\r\r".join(
    [
        "Pursuant to U.S. Note 20(f), Subchapter III, Chapter 99, HTSUS, products of China "
        "are subject to an additional 25 percent ad valorem rate of duty. At the time of "
        "importation, you must report the Chapter 99 subheading, i.e., 9903.88.15, in "
        "addition to subheading 8504.40.9580, HTSUS.",
        "Duty rates are provided for your convenience and are subject to change.",
        "If you have any questions regarding the ruling, contact National Import Specialist "
        "Pat Example at pat.example@cbp.dhs.gov.",
    ]
)


def letter(
    *,
    sep: str,
    description: str = DEFAULT_DESCRIPTION,
    analysis: str | None = None,
    extra_closing: str | None = None,
) -> str:
    """A one-product letter; `analysis` goes before the holding, `extra_closing` after it."""
    reasoning = DEFAULT_REASONING
    if analysis is not None:
        reasoning = analysis + sep + reasoning
    if extra_closing is not None:
        reasoning = reasoning + sep + extra_closing
    return ruling_text(description=description, reasoning=reasoning, sep=sep)


MULTI_PRODUCT = ruling_text(
    sep="\r\r",
    description="\r\r".join(
        [
            "The first item under consideration is a desk charger with two USB ports, housed "
            "in a white plastic case.",
            "The second item is a braided charging cable, one meter long, with a USB connector "
            "at each end.",
        ]
    ),
    reasoning="\r\r".join(
        [
            GRI_PARAGRAPH,
            "The applicable subheading for the desk charger will be 8504.40.9580, HTSUS, which "
            "provides for static converters.",
            "The cable is an insulated conductor fitted with connectors, provided for in "
            "heading 8544.",
            "The applicable subheading for the charging cable will be 8544.42.9090, HTSUS, "
            "which provides for other insulated electric conductors fitted with connectors.",
        ]
    ),
)

GLUED_GREETING = ruling_text(sep="\r\r").replace(
    "from China\r\rDear Ms. Roe:", "from ChinaDear Ms. Roe:"
)

NO_HOLDING = ruling_text(
    sep="\r\r",
    reasoning="We cannot issue a ruling on this item without a sample and a parts list.",
)
