"""Synthetic ruling letters shaped like CROSS text. Invented names and addresses only."""

DEFAULT_DESCRIPTION = (
    "The merchandise under consideration is a desk charger with two USB ports. "
    "The charger converts household alternating current to direct current at five volts. "
    "It is housed in a white plastic case and measures approximately three inches by two "
    "inches. It is sold at retail with a detachable power cord."
)
DEFAULT_REASONING = (
    "The applicable subheading for the desk charger will be 8504.40.9580, Harmonized Tariff "
    "Schedule of the United States (HTSUS), which provides for static converters."
)
CLOSING = (
    "The rate of duty will be free. This ruling is being issued under the provisions of "
    "Part 177 of the Customs and Border Protection Regulations (19 C.F.R. 177). Sincerely, "
    "(for) Pat Example Director National Commodity Specialist Division"
)


def ruling_text(
    number: str = "N300001",
    *,
    addressee: str = "Jane Roe",
    company: str = "Acme Widgets Inc.",
    street: str = "100 Main Street",
    city: str = "Springfield, IL 62701",
    dear: str = "Ms. Roe",
    description: str = DEFAULT_DESCRIPTION,
    reasoning: str = DEFAULT_REASONING,
    sep: str = "  ",
) -> str:
    """A ruling letter whose parts are joined by `sep`, as CROSS joins lines and blocks."""
    parts = [
        number,
        "May 2, 2025",
        "CLA-2-85:OT:RR:NC:N2:212",
        "CATEGORY: Classification",
        "TARIFF NO.: 8504.40.9580",
        addressee,
        company,
        street,
        city,
        "RE: The tariff classification of a desk charger from China",
        f"Dear {dear}:",
        "In your letter dated April 1, 2025, you requested a tariff classification ruling.",
        description,
        reasoning,
        CLOSING,
    ]
    return sep.join(parts)
