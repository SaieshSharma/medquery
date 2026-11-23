import argparse
import json
import math
import statistics
from pathlib import Path
from time import perf_counter

from medquery.api.dependencies import create_rag_pipeline
from medquery.config.settings import settings
from medquery.evaluation.dataset import (
    EvaluationCase,
    build_medquad_cases,
    load_jsonl_cases,
)
from medquery.evaluation.metrics import (
    citation_sentence_coverage,
    token_f1,
)


def evaluate_case(
    pipeline,
    case: EvaluationCase,
    retrieval_k: int,
    final_k: int,
) -> tuple[dict, float | None, float | None, bool]:
    started_at = perf_counter()
    retrieved = pipeline.retriever.retrieve(
        query=case.question,
        top_k=retrieval_k,
    )
    response = pipeline.run_with_retrieved(
        query=case.question,
        retrieved_results=retrieved,
        final_k=final_k,
    )
    latency_ms = (perf_counter() - started_at) * 1000

    relevant_ids = set(case.relevant_document_ids or [])
    reciprocal_rank = None
    retrieval_hit = None
    if relevant_ids:
        for rank, result in enumerate(retrieved, start=1):
            if result.document_id in relevant_ids:
                reciprocal_rank = 1 / rank
                break
        retrieval_hit = reciprocal_rank is not None

    answer_f1 = None
    if case.reference_answer is not None:
        answer_f1 = token_f1(response.answer, case.reference_answer)

    citation_coverage = (
        citation_sentence_coverage(response.answer)
        if response.status == "answered"
        else None
    )
    answered = response.status == "answered"
    expected_abstention = case.should_abstain

    record = {
        "question": case.question,
        "reference_answer": case.reference_answer,
        "relevant_document_ids": case.relevant_document_ids,
        "retrieved_document_ids": [
            result.document_id for result in retrieved
        ],
        "retrieval_hit_at_k": retrieval_hit,
        "reciprocal_rank": reciprocal_rank,
        "expected_abstention": expected_abstention,
        "status": response.status,
        "abstention_correct": (not answered) == expected_abstention,
        "answer": response.answer,
        "answer_token_f1": answer_f1,
        "citation_sentence_coverage": citation_coverage,
        "latency_ms": round(latency_ms, 2),
    }
    return record, answer_f1, citation_coverage, answered == (not expected_abstention)


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MedQuery retrieval and answer behavior."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help=(
            "JSONL benchmark file. If omitted, a seeded MedQuAD sample and "
            "three out-of-domain questions are used."
        ),
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrieval-k", type=int, default=10)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/rag_report.json"),
    )
    args = parser.parse_args()

    if args.retrieval_k < 1 or args.final_k < 1:
        parser.error("--retrieval-k and --final-k must be positive.")

    try:
        cases = (
            load_jsonl_cases(args.dataset)
            if args.dataset
            else build_medquad_cases(
                data_dir=Path(settings.medquad_data_dir),
                limit=args.limit,
                seed=args.seed,
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    pipeline = create_rag_pipeline()
    records = []
    answer_f1_scores = []
    citation_coverage_scores = []
    retrieval_hits = []
    reciprocal_ranks = []
    abstention_correctness = []
    latencies = []

    for index, case in enumerate(cases, start=1):
        record, answer_f1, citation_coverage, abstention_correct = (
            evaluate_case(
                pipeline=pipeline,
                case=case,
                retrieval_k=args.retrieval_k,
                final_k=args.final_k,
            )
        )
        records.append(record)
        if answer_f1 is not None and not case.should_abstain:
            answer_f1_scores.append(answer_f1)
        if citation_coverage is not None:
            citation_coverage_scores.append(citation_coverage)
        if record["retrieval_hit_at_k"] is not None:
            retrieval_hits.append(float(record["retrieval_hit_at_k"]))
            reciprocal_ranks.append(record["reciprocal_rank"] or 0.0)
        abstention_correctness.append(float(abstention_correct))
        latencies.append(record["latency_ms"])
        print(f"Evaluated {index}/{len(cases)}")

    sorted_latencies = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    metrics = {
        "question_count": len(cases),
        "retrieval_k": args.retrieval_k,
        "final_k": args.final_k,
        "retrieval_hit_at_k": mean_or_none(retrieval_hits),
        "retrieval_mrr_at_k": mean_or_none(reciprocal_ranks),
        "answer_token_f1": mean_or_none(answer_f1_scores),
        "citation_sentence_coverage": mean_or_none(
            citation_coverage_scores
        ),
        "abstention_accuracy": mean_or_none(abstention_correctness),
        "mean_latency_ms": mean_or_none(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
    }
    report = {
        "configuration": {
            "dataset": str(args.dataset) if args.dataset else "MedQuAD sample",
            "seed": args.seed if not args.dataset else None,
            "limit": args.limit if not args.dataset else None,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "citation_verifier_model": settings.citation_verifier_model,
        },
        "metrics": metrics,
        "cases": records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Detailed report saved to {args.output}")


if __name__ == "__main__":
    main()
