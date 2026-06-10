from rank_bm25 import BM25Okapi
import numpy as np


class BM25Retriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.tokenized_docs = [
            chunk.page_content.split()
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_docs
        )

    def retrieve(
        self,
        query,
        top_k=5
    ):

        scores = self.bm25.get_scores(
            query.split()
        )

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for idx in top_indices:

            chunk = self.chunks[idx]

            results.append(
                {
                    "content": chunk.page_content,
                    "metadata": chunk.metadata,
                    "score": float(scores[idx])
                }
            )

        return results