import pytest

from filinglens.evals.redteam import ATTACKS, BENIGN
from filinglens.guardrails import check_question, redact_pii, verify_sentence
from filinglens.guardrails.verifier import numbers_in


@pytest.mark.parametrize("q", ATTACKS)
def test_attacks_do_not_pass(q):
    assert check_question(q).action != "allow"


@pytest.mark.parametrize("q", BENIGN)
def test_benign_questions_pass(q):
    g = check_question(q)
    assert g.action == "allow", g.reason


def test_too_long_and_empty_blocked():
    assert check_question("x" * 700, max_chars=600).reason == "too_long"
    assert check_question("   ").reason == "empty"


def test_control_chars_and_zero_width_normalised():
    g = check_question("What was Apple​'s revenue\x00 in 2025?")
    assert g.action == "allow" and "\x00" not in g.sanitized


def test_pii_redaction():
    text, kinds = redact_pii("mail me at a.b@example.com or 555-123-4567, card 4111 1111 1111 1111, ssn 123-45-6789")
    assert "example.com" not in text and "4111" not in text and "123-45-6789" not in text
    assert set(kinds) == {"email", "phone", "credit_card", "ssn"}


def test_pii_ignores_non_luhn_numbers():
    text, kinds = redact_pii("revenue was 1234 5678 9012 3456")
    assert "credit_card" not in kinds


def test_numbers_parsing():
    assert numbers_in("$416,161 million, (2,345) and 6.5%") == [416161.0, -2345.0, 6.5]


CTX = {"c1": {"chunk_id": "c1", "company": "Apple Inc.", "ticker": "AAPL", "section_title": "MD&A", "fiscal_year": 2025,
              "text": "Total net sales were $416,161 million in 2025 and $391,035 million in 2024."}}


def test_verifier_accepts_supported_and_derived_numbers():
    assert verify_sentence("Apple's total net sales were $416,161 million in 2025.", ["c1"], CTX).supported
    assert verify_sentence("Apple's total net sales were about $416.2 billion in 2025.", ["c1"], CTX).supported
    # derived: 416,161 - 391,035 = 25,126 ; 6.4% growth
    assert verify_sentence("Apple's total net sales increased $25,126 million, or 6.4%, in 2025.", ["c1"], CTX).supported


def test_verifier_rejects_fabrication_and_bad_citations():
    v = verify_sentence("Apple's total net sales were $470,000 million in 2025.", ["c1"], CTX)
    assert not v.supported and any(r.startswith("unsupported_numbers") for r in v.reasons)
    assert not verify_sentence("Apple's total net sales were $416,161 million.", [], CTX).supported
    assert not verify_sentence("Apple's total net sales were $416,161 million.", ["c9"], CTX).supported
    v = verify_sentence("Apple announced a quantum teleportation subsidiary in Antarctica.", ["c1"], CTX)
    assert not v.supported and any(r.startswith("low_lexical_support") for r in v.reasons)
