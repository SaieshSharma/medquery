import re
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from medquery.generation.citation import CitationValidator

SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")
WORD_PATTERN = re.compile(r"\S+")
ENTAILMENT_LABEL = 1


@dataclass
class EntailmentValidationResult:
    valid: bool
    unsupported_claims: list[str]


class CitationEntailmentVerifier:
    def __init__(
        self,
        model_name: str,
        min_entailment_probability: float = 0.55,
    ) -> None:
        self.model_name = model_name
        self.min_entailment_probability = min_entailment_probability
        self._model: CrossEncoder | None = None

    def _get_model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    @staticmethod
    def _split_evidence(text: str, max_words: int = 100) -> list[str]:
        sentences = SENTENCE_PATTERN.split(text.strip())
        evidence_chunks: list[str] = []
        current_words: list[str] = []

        for sentence in sentences:
            words = WORD_PATTERN.findall(sentence)
            if not words:
                continue

            while len(words) > max_words:
                if current_words:
                    evidence_chunks.append(" ".join(current_words))
                    current_words = []
                evidence_chunks.append(" ".join(words[:max_words]))
                words = words[max_words:]

            if current_words and len(current_words) + len(words) > max_words:
                evidence_chunks.append(" ".join(current_words))
                current_words = []

            current_words.extend(words)

        if current_words:
            evidence_chunks.append(" ".join(current_words))

        return evidence_chunks

    def verify(
        self,
        answer: str,
        evidence_by_citation: dict[int, str],
    ) -> EntailmentValidationResult:
        unsupported_claims: list[str] = []
        claims: list[tuple[str, list[int]]] = []

        for sentence in SENTENCE_PATTERN.split(answer.strip()):
            citation_ids = [
                int(citation_id)
                for citation_id in CitationValidator.CITATION_PATTERN.findall(
                    sentence
                )
            ]
            claim = CitationValidator.CITATION_PATTERN.sub("", sentence).strip()
            claim = claim.lstrip("-*• ").strip()
            if not claim:
                continue
            if not citation_ids:
                unsupported_claims.append(claim)
                continue
            claims.append((claim, citation_ids))

        if unsupported_claims:
            return EntailmentValidationResult(
                valid=False,
                unsupported_claims=unsupported_claims,
            )

        pairs: list[tuple[str, str]] = []
        pair_claim_indexes: list[int] = []

        for claim_index, (claim, citation_ids) in enumerate(claims):
            for citation_id in citation_ids:
                evidence = evidence_by_citation.get(citation_id)
                if evidence is None:
                    continue
                for evidence_chunk in self._split_evidence(evidence):
                    pairs.append((evidence_chunk, claim))
                    pair_claim_indexes.append(claim_index)

        if claims and not pairs:
            return EntailmentValidationResult(
                valid=False,
                unsupported_claims=[claim for claim, _ in claims],
            )

        if not pairs:
            return EntailmentValidationResult(
                valid=False,
                unsupported_claims=["Answer did not contain a verifiable claim."],
            )

        probabilities = self._get_model().predict(
            pairs,
            apply_softmax=True,
            show_progress_bar=False,
        )
        supported_claim_indexes = {
            pair_claim_indexes[index]
            for index, scores in enumerate(probabilities)
            if int(scores.argmax()) == ENTAILMENT_LABEL
            and float(scores[ENTAILMENT_LABEL])
            >= self.min_entailment_probability
        }

        for claim_index, (claim, _) in enumerate(claims):
            if claim_index not in supported_claim_indexes:
                unsupported_claims.append(claim)

        return EntailmentValidationResult(
            valid=not unsupported_claims,
            unsupported_claims=unsupported_claims,
        )
