import re
from dataclasses import dataclass

from sentence_transformers import CrossEncoder

from medquery.generation.citation import CitationValidator

SENTENCE_PATTERN = re.compile(
    r"(?<=\])\s+(?=[A-Z0-9])|(?<=[.!?])\s+(?=[A-Z0-9])|\n+"
)
WORD_PATTERN = re.compile(r"\S+")
ENTAILMENT_LABEL = 1


@dataclass
class EntailmentValidationResult:
    valid: bool
    unsupported_claims: list[str]
    answer: str | None = None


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
        claims: list[tuple[str, str, list[int]]] = []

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
            claims.append((sentence, claim, citation_ids))

        pairs: list[tuple[str, str]] = []
        pair_references: list[tuple[int, int]] = []

        for claim_index, (_, claim, _) in enumerate(claims):
            for citation_id, evidence in evidence_by_citation.items():
                for evidence_chunk in self._split_evidence(evidence):
                    pairs.append((evidence_chunk, claim))
                    pair_references.append((claim_index, citation_id))

        if not pairs:
            return EntailmentValidationResult(
                valid=False,
                unsupported_claims=[claim for _, claim, _ in claims]
                or ["Answer did not contain a verifiable claim."],
            )

        probabilities = self._get_model().predict(
            pairs,
            apply_softmax=True,
            show_progress_bar=False,
        )
        supported_sources_by_claim: dict[int, set[int]] = {}
        for index, scores in enumerate(probabilities):
            if (
                int(scores.argmax()) == ENTAILMENT_LABEL
                and float(scores[ENTAILMENT_LABEL])
                >= self.min_entailment_probability
            ):
                claim_index, citation_id = pair_references[index]
                supported_sources_by_claim.setdefault(
                    claim_index, set()
                ).add(citation_id)

        verified_sentences: list[str] = []
        for claim_index, (sentence, claim, citation_ids) in enumerate(claims):
            supported_ids = supported_sources_by_claim.get(claim_index, set())
            if not supported_ids:
                unsupported_claims.append(claim)
                continue

            cited_support = supported_ids.intersection(citation_ids)
            verified_ids = sorted(cited_support or supported_ids)
            clean_sentence = CitationValidator.CITATION_PATTERN.sub(
                "", sentence
            ).strip()
            citations = " ".join(f"[{citation_id}]" for citation_id in verified_ids)
            verified_sentences.append(f"{clean_sentence} {citations}")

        if unsupported_claims:
            return EntailmentValidationResult(
                valid=False,
                unsupported_claims=unsupported_claims,
            )

        verified_answer = " ".join(verified_sentences)
        return EntailmentValidationResult(
            valid=True,
            unsupported_claims=[],
            answer=verified_answer,
        )
