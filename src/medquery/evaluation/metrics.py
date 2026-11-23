import re
from collections import Counter

TOKEN_PATTERN = re.compile(r"\b\w+\b")
CITATION_PATTERN = re.compile(r"\[\d+\]")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")


def token_f1(prediction: str, reference: str) -> float:
    prediction_tokens = TOKEN_PATTERN.findall(
        CITATION_PATTERN.sub("", prediction).casefold()
    )
    reference_tokens = TOKEN_PATTERN.findall(reference.casefold())
    if not prediction_tokens or not reference_tokens:
        return 0.0

    overlap = sum(
        (Counter(prediction_tokens) & Counter(reference_tokens)).values()
    )
    if not overlap:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def citation_sentence_coverage(answer: str) -> float:
    sentences = [
        sentence.strip()
        for sentence in SENTENCE_PATTERN.split(answer.strip())
        if sentence.strip()
    ]
    if not sentences:
        return 0.0

    cited_sentences = sum(
        bool(CITATION_PATTERN.search(sentence))
        for sentence in sentences
    )
    return cited_sentences / len(sentences)
