import ollama

from retrieval.dense import dense_retrieve
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank


class DeepSearchAgent:

    def __init__(self, bm25_retriever):
        self.bm25 = bm25_retriever

    def decompose_query(self, query):

        prompt = f"""
Break the following research question into
3 to 5 smaller searchable questions.

Question:
{query}

Return only the questions.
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

        content = response["message"]["content"]

        subqueries = []

        for line in content.split("\n"):

            line = line.strip()

            if line:
                line = (
                    line.replace("-", "")
                        .replace("*", "")
                        .strip()
                )

                subqueries.append(line)

        return subqueries

    def retrieve_for_subquery(
        self,
        subquery
    ):

        dense_results = dense_retrieve(
            subquery
        )

        sparse_results = self.bm25.retrieve(
            subquery
        )

        fused_results = reciprocal_rank_fusion(
            dense_results,
            sparse_results
        )

        return fused_results

    def search(
        self,
        query
    ):

        subqueries = self.decompose_query(
            query
        )

        all_results = []

        for subquery in subqueries:

            results = self.retrieve_for_subquery(
                subquery
            )

            all_results.extend(
                results
            )

        final_results = rerank(
            query,
            all_results,
            top_k=10
        )

        return final_results