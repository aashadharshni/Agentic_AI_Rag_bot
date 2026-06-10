def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):

    scores = {}

    for rank, item in enumerate(dense_results):

        chunk_id = item["metadata"]["chunk_id"]

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + (1 / (k + rank + 1))
        )

    for rank, item in enumerate(sparse_results):

        chunk_id = item["metadata"]["chunk_id"]

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + (1 / (k + rank + 1))
        )

    merged = {}

    for item in dense_results + sparse_results:

        chunk_id = item["metadata"]["chunk_id"]

        if chunk_id not in merged:
            merged[chunk_id] = item

    final_results = []

    for chunk_id, score in scores.items():

        item = merged[chunk_id]

        item["rrf_score"] = score

        final_results.append(item)

    final_results.sort(
        key=lambda x: x["rrf_score"],
        reverse=True
    )

    return final_results