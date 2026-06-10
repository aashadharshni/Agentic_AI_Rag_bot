def calculate_confidence(
    similarity_score,
    source_diversity,
    sufficiency_score,
    retry_score,
    verification_score
):

    confidence = (
        similarity_score * 0.30
        + source_diversity * 0.20
        + sufficiency_score * 0.20
        + retry_score * 0.15
        + verification_score * 0.15
    )

    return round(
        confidence,
        2
    )