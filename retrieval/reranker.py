from sentence_transformers import CrossEncoder


reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank(
    query,
    retrieved_docs,
    top_k=5
):

    pairs = []

    for doc in retrieved_docs:

        pairs.append(
            (
                query,
                doc["content"]
            )
        )

    scores = reranker_model.predict(
        pairs
    )

    for doc, score in zip(
        retrieved_docs,
        scores
    ):

        doc["rerank_score"] = float(score)

    retrieved_docs.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return retrieved_docs[:top_k]