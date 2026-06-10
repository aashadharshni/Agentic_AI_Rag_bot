def classify_query(query: str):

    query = query.lower()

    comparison_keywords = [
        "compare",
        "difference",
        "versus",
        "vs"
    ]

    decision_keywords = [
        "should",
        "recommend",
        "choose",
        "best"
    ]

    multi_hop_keywords = [
        "and",
        "relationship",
        "impact",
        "affect"
    ]

    if any(k in query for k in comparison_keywords):
        return "Comparison"

    if any(k in query for k in decision_keywords):
        return "Decision Support"

    if any(k in query for k in multi_hop_keywords):
        return "Multi-Hop"

    return "Fact Retrieval"