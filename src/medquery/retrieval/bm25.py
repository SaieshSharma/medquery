import math
import re
from collections import Counter


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class BM25Index:
    def __init__(
        self,
        documents: list[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.document_ids: list[str] = []
        self.document_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        total_length = 0

        for document_id, text in documents:
            tokens = TOKEN_PATTERN.findall(text.casefold())
            frequencies = Counter(tokens)
            document_index = len(self.document_ids)
            self.document_ids.append(document_id)
            self.document_lengths.append(len(tokens))
            for term, frequency in frequencies.items():
                self.postings.setdefault(term, []).append(
                    (document_index, frequency)
                )
            total_length += len(tokens)

        self.average_length = total_length / max(len(documents), 1)

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        query_terms = set(TOKEN_PATTERN.findall(query.casefold()))
        if not query_terms or not self.document_ids:
            return []

        document_count = len(self.document_ids)
        average_length = max(self.average_length, 1)
        scores: dict[int, float] = {}

        for term in query_terms:
            postings = self.postings.get(term, [])
            if not postings:
                continue

            document_frequency = len(postings)
            inverse_document_frequency = math.log(
                1
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )

            for document_index, term_frequency in postings:
                document_length = self.document_lengths[document_index]
                length_normalization = self.k1 * (
                    1 - self.b + self.b * document_length / average_length
                )
                scores[document_index] = scores.get(document_index, 0.0) + (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + length_normalization)
                )

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            (self.document_ids[index], score)
            for index, score in ranked[:limit]
        ]
