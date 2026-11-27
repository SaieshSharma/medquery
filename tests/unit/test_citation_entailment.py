import numpy as np

from medquery.generation.citation_entailment import (
    CitationEntailmentVerifier,
)


class KeywordSupportModel:
    def predict(
        self,
        pairs,
        apply_softmax=True,
        show_progress_bar=False,
    ):
        scores = []
        for evidence, claim in pairs:
            supported = any(
                keyword in evidence.lower() and keyword in claim.lower()
                for keyword in ("thirst", "urination")
            )
            scores.append(
                [0.02, 0.96, 0.02]
                if supported
                else [0.04, 0.05, 0.91]
            )
        return np.asarray(scores)


def make_verifier() -> CitationEntailmentVerifier:
    verifier = CitationEntailmentVerifier("unused-in-test")
    verifier._model = KeywordSupportModel()
    return verifier


def test_reassigns_claim_to_retrieved_source_that_supports_it() -> None:
    verifier = make_verifier()

    result = verifier.verify(
        answer=(
            "Diabetes can cause thirst. [1] "
            "Frequent urination can occur. [1]"
        ),
        evidence_by_citation={
            1: "This passage discusses unrelated material.",
            2: "Diabetes symptoms may include thirst and frequent urination.",
        },
    )

    assert result.valid is True
    assert result.answer == (
        "Diabetes can cause thirst. [2] "
        "Frequent urination can occur. [2]"
    )


def test_adds_citation_when_supported_claim_has_no_citation() -> None:
    verifier = make_verifier()

    result = verifier.verify(
        answer="Diabetes can cause thirst.",
        evidence_by_citation={
            1: "Diabetes symptoms may include increased thirst.",
        },
    )

    assert result.valid is True
    assert result.answer == "Diabetes can cause thirst. [1]"


def test_keeps_abstaining_when_no_retrieved_source_supports_claim() -> None:
    verifier = make_verifier()

    result = verifier.verify(
        answer="Diabetes can cause thirst. [1]",
        evidence_by_citation={
            1: "This passage discusses unrelated material.",
        },
    )

    assert result.valid is False
    assert result.unsupported_claims == ["Diabetes can cause thirst."]

