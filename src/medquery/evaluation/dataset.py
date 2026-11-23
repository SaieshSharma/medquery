import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medquery.ingestion.medquad import load_medquad


@dataclass
class EvaluationCase:
    question: str
    reference_answer: str | None = None
    relevant_document_ids: list[str] | None = None
    should_abstain: bool = False


OUT_OF_DOMAIN_QUESTIONS = [
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "What is the best strategy for chess?",
]


def load_jsonl_cases(path: Path) -> list[EvaluationCase]:
    cases = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            item: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number} of {path}."
            ) from error
        if not isinstance(item, dict):
            raise ValueError(f"Line {line_number} of {path} must be an object.")

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Line {line_number} of {path} must have a question."
            )

        reference_answer = item.get("reference_answer")
        relevant_document_ids = item.get("relevant_document_ids")
        if relevant_document_ids is not None:
            if not isinstance(relevant_document_ids, list):
                raise ValueError(
                    f"Line {line_number} relevant_document_ids must be a list."
                )
            relevant_document_ids = [
                str(document_id) for document_id in relevant_document_ids
            ]
        should_abstain = item.get("should_abstain", False)
        if not isinstance(should_abstain, bool):
            raise ValueError(
                f"Line {line_number} should_abstain must be a boolean."
            )

        cases.append(
            EvaluationCase(
                question=question.strip(),
                reference_answer=(
                    reference_answer.strip()
                    if isinstance(reference_answer, str)
                    else None
                ),
                relevant_document_ids=relevant_document_ids,
                should_abstain=should_abstain,
            )
        )

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")
    return cases


def _medquad_question_and_answer(text: str) -> tuple[str, str] | None:
    question_line = next(
        (
            line.removeprefix("Question: ").strip()
            for line in text.splitlines()
            if line.startswith("Question: ")
        ),
        "",
    )
    answer_start = text.find("\nAnswer: ")
    if not question_line or answer_start == -1:
        return None

    answer = text[answer_start + len("\nAnswer: ") :]
    focus_start = answer.find("\nFocus: ")
    if focus_start >= 0:
        answer = answer[:focus_start]
    answer = answer.strip()
    if not answer:
        return None
    return question_line, answer


def build_medquad_cases(
    data_dir: Path,
    limit: int,
    seed: int,
) -> list[EvaluationCase]:
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    documents = load_medquad(data_dir=data_dir, require_answers=True)
    eligible_cases = []
    for document in documents:
        parsed = _medquad_question_and_answer(document.text)
        if parsed is None:
            continue
        question, answer = parsed
        eligible_cases.append(
            EvaluationCase(
                question=question,
                reference_answer=answer,
                relevant_document_ids=[document.document_id],
            )
        )

    if not eligible_cases:
        raise ValueError(f"No usable question-answer pairs found in {data_dir}.")

    eligible_cases.sort(key=lambda case: case.relevant_document_ids[0])
    sample_size = min(limit, len(eligible_cases))
    selected_cases = random.Random(seed).sample(eligible_cases, sample_size)
    selected_cases.extend(
        EvaluationCase(question=question, should_abstain=True)
        for question in OUT_OF_DOMAIN_QUESTIONS
    )
    return selected_cases
