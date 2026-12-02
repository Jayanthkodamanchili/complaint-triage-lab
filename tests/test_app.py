"""Quick checks that the app still works, run with: uv run pytest"""

import pytest
from pydantic import ValidationError

from complaint_triage import app
from complaint_triage.schemas import TriageResult


# Test 1: the answer sheet refuses a product that is not one of our 5
def test_schema_rejects_unknown_product():
    bad = '{"product": "student_loan", "issue": "late fee", "urgency": "high", "summary": "x"}'
    with pytest.raises(ValidationError):
        TriageResult.model_validate_json(bad)


# Test 2: an easy complaint is answered by free TF-IDF alone (no LLM, $0)
def test_router_easy_case_uses_no_llm():
    text = "My credit card was charged twice for one hotel booking and the bank refuses to refund it."
    answer, note = app.classify_in_app(text, app.ROUTER)
    assert answer["product"] == "credit_card"
    assert "did not call any LLM" in note


# Test 3: in demo mode a paid model is never called for new text
def test_demo_mode_never_calls_paid_model():
    assert app.LIVE is False
    answer, note = app.classify_in_app("My mortgage payment went up.", "GPT-6 Luna")
    assert answer is None
    assert "switched off" in note


# Test 4: the "charms" replay goes TF-IDF (unsure) -> Claude -> credit_card
def test_router_hard_case_replays_claude():
    charms = next(case for case in app.SHOWCASE if "charms" in case["title"])
    answer, note = app.classify_in_app(charms["complaint"], app.ROUTER)
    assert answer["product"] == "credit_card"
    assert "router asks Claude" in note
