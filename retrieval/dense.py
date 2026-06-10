from ingestion.vectorstore import load_vector_store


def dense_retrieve(query, k=5):

    vector_db = load_vector_store()

    results = vector_db.similarity_search_with_score(
        query,
        k=k
    )

    retrieved_docs = []

    for doc, score in results:

        retrieved_docs.append(
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score)
            }
        )

    return retrieved_docs