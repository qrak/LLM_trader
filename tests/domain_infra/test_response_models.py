

import pytest
from pydantic import ValidationError

from src.platforms.ai_providers.response_models import SocialAssessmentModel


@pytest.mark.parametrize("evidence", [
    [1],
    [{"id": "1", "quote": "Bitcoin may rally"}],
    [{"id": 1.5, "quote": "Bitcoin may rally"}],
    [{"id": True, "quote": "Bitcoin may rally"}],
    [{"id": 1, "quote": "   "}],
    [{"id": 1, "quote": "x" * 241}],
    [{"id": 1, "quote": "Bitcoin may rally"}, {"id": 1, "quote": "Price may rise"}],
])
def test_social_evidence_requires_distinct_ids_and_nonempty_quotes(evidence):
    with pytest.raises(ValidationError):
        SocialAssessmentModel.model_validate({"outlook": "BULLISH", "evidence": evidence})


def test_social_insufficient_evidence_needs_no_ids():
    model = SocialAssessmentModel.model_validate({"outlook": "INSUFFICIENT_EVIDENCE", "evidence": []})
    assert model.evidence == []
