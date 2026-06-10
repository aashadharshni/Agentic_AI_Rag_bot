import ollama

from agents.query_classifier import classify_query
from agents.query_rewriter import rewrite_query
from agents.decomposer import decompose_query

from retrieval.dense import dense_retrieve
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank

from verification.faithfulness import verify_answer
from verification.confidence import calculate_confidence
from agents.deep_search_agent import DeepSearchAgent

class AgentOrchestrator:

    def __init__(self, bm25_retriever):

        self.bm25 = bm25_retriever

        self.deep_search_agent = (
           DeepSearchAgent(
             bm25_retriever
        )
    )

    def assess_sufficiency(self, results):

        if len(results) >= 3:
            return True

        return False

    def generate_answer(
        self,
        query,
        context,
        persona
    ):

        persona_prompt = ""

        if persona == "Junior Researcher":

            persona_prompt = """
Explain step by step.
Explain technical terms.
Use beginner friendly language.
"""

        elif persona == "Senior Scientist":

            persona_prompt = """
Be concise.
Be technical.
Focus on findings.
"""

        else:

            persona_prompt = """
Provide evidence.
Mention limitations.
Discuss confidence.
"""

        prompt = f"""
{persona_prompt}

Question:
{query}

Context:
{context}

Answer only from context.
"""

        response = ollama.chat(
           model="llama3.2:1b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]

    def process_query(
        self,
        query,
        persona="Junior Researcher",
        deep_search=False
    ):

        query_type = classify_query(query)

        rewritten_query = rewrite_query(query)

        retrieval_attempts = 0

        dense_results = dense_retrieve(
            rewritten_query
        )

        sparse_results = self.bm25.retrieve(
            rewritten_query
        )

        retrieval_attempts += 1

        fused_results = reciprocal_rank_fusion(
            dense_results,
            sparse_results
        )

        reranked_results = rerank(
            rewritten_query,
            fused_results
        )

        retrieval_sufficient = (
            self.assess_sufficiency(
                reranked_results
            )
        )

        if not retrieval_sufficient:

            expanded_query = (
                rewritten_query
                + " detailed explanation"
            )

            dense_results = dense_retrieve(
                expanded_query
            )

            sparse_results = self.bm25.retrieve(
                expanded_query
            )

            retrieval_attempts += 1

            fused_results = reciprocal_rank_fusion(
                dense_results,
                sparse_results
            )

            reranked_results = rerank(
                expanded_query,
                fused_results
            )

            deep_search_used = (
        query_type == "Multi-Hop"
        or query_type == "Decision Support"
        or not retrieval_sufficient
        or deep_search
    )
            if deep_search_used:

                reranked_results = (
                    self.deep_search_agent.search(
                        query
                    )
                )

            combined_results = []

            for subquery in subqueries:
                

                dense = dense_retrieve(
                    subquery
                )

                sparse = self.bm25.retrieve(
                    subquery
                )

                merged = reciprocal_rank_fusion(
                    dense,
                    sparse
                )

                combined_results.extend(
                    merged
                )

            reranked_results = rerank(
                query,
                combined_results,
                top_k=10
            )

        context = "\n\n".join([
            doc["content"]
            for doc in reranked_results
        ])

        answer = self.generate_answer(
            query,
            context,
            persona
        )

        verification = verify_answer(
            answer,
            context
        )

        verification_score = (
            1.0
            if "SUPPORTED"
            in verification.upper()
            else 0.5
        )

        confidence = calculate_confidence(
            similarity_score=0.85,
            source_diversity=0.80,
            sufficiency_score=(
                1.0
                if retrieval_sufficient 
                else 0.5
            ),
            retry_score=(
                1.0
                if retrieval_attempts == 1
                else 0.7
            ),
            verification_score=verification_score
        )

        used_chunks = []

        for doc in reranked_results:

            used_chunks.append(
                doc["metadata"][
                    "chunk_id"
                ]
            )

        return {
            "query_type": query_type,
            "original_query": query,
            "rewritten_query": rewritten_query,
            "deep_search_used": (
                query_type
                in [
                    "Multi-Hop",
                    "Decision Support"
                ]
                or not retrieval_sufficient
                or deep_search
            ),
            "retrieval_attempts":
                retrieval_attempts,
            "retrieval_sufficient":
                retrieval_sufficient,
            "confidence_score":
                confidence,
            "used_chunks":
                used_chunks,
            "answer":
                answer
        }