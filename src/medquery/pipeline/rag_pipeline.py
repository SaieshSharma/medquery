from medquery.generation.citation import CitationValidator
from medquery.generation.citation_entailment import CitationEntailmentVerifier
from medquery.generation.context import ContextBuilder
from medquery.generation.groq_generator import GroqGenerator
from medquery.guardrails.relevance import RelevanceGuardrail
from medquery.retrieval.reranker import Reranker
from medquery.retrieval.retriever import Retriever
from medquery.schemas.response import RAGResponse
from medquery.schemas.retrieval import RetrievalResult


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        generator: GroqGenerator,
        relevance_guardrail: RelevanceGuardrail,
        citation_verifier: CitationEntailmentVerifier | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.relevance_guardrail = relevance_guardrail
        self.citation_verifier = citation_verifier
        self.context_builder = ContextBuilder()
        self.citation_validator = CitationValidator()

    def run(
        self,
        query: str,
        retrieval_k: int = 10,
        final_k: int = 5,
    ) -> RAGResponse:
        retrieved_results = self.retriever.retrieve(
            query=query,
            top_k=retrieval_k,
        )
        return self.run_with_retrieved(
            query=query,
            retrieved_results=retrieved_results,
            final_k=final_k,
        )

    def run_with_retrieved(
        self,
        query: str,
        retrieved_results: list[RetrievalResult],
        final_k: int = 5,
    ) -> RAGResponse:

        guardrail_result = self.relevance_guardrail.check(
            retrieved_results
        )

        if not guardrail_result.allowed:
            return RAGResponse(
                answer=(
                    "I don't have enough relevant medical information "
                    "in my knowledge base to answer this question reliably."
                ),
                sources=[],
                status="abstained",
            )

        reranked_results = self.reranker.rerank(
            query=query,
            results=retrieved_results,
            top_k=final_k,
        )

        context = self.context_builder.build(reranked_results)

        answer = self.generator.generate(
            query=query,
            context=context,
        )

        if self.citation_verifier is not None:
            evidence_by_citation = {
                citation_id: result.text
                for citation_id, result in enumerate(reranked_results, start=1)
            }
            entailment_result = self.citation_verifier.verify(
                answer=answer,
                evidence_by_citation=evidence_by_citation,
            )

            if not entailment_result.valid:
                return RAGResponse(
                    answer=(
                        "I couldn't verify that every claim in the answer "
                        "is supported by the retrieved medical sources."
                    ),
                    sources=[],
                    status="abstained",
                )
            answer = entailment_result.answer or answer

        citation_result = self.citation_validator.validate(
            answer=answer,
            sources=context.sources,
        )

        if not citation_result.valid:
            return RAGResponse(
                answer=(
                    "I couldn't generate a reliably cited answer "
                    "from the available medical sources."
                ),
                sources=[],
                status="abstained",
            )
        
        return RAGResponse(
            answer=answer,
            sources=context.sources,
            status="answered",
        )

