
"""
Retrieval evaluation metrics.

Measures how effectively a retrieval strategy finds relevant
academic passages using Recall@K and Mean Reciprocal Rank (MRR).
"""


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Calculate Recall@K.

    Recall@K measures the proportion of relevant passages
    that appear within the first K retrieved results.
    """

    if k <= 0:
        raise ValueError("K must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved_top_k = retrieved_ids[:k]
    relevant_found = set(retrieved_top_k) & set(relevant_ids)

    return len(relevant_found) / len(set(relevant_ids))


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Calculate the reciprocal rank of the first relevant result.

    Returns zero when no relevant passage is retrieved.
    """

    relevant_set = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(retrieved_results, relevant_ids):
    """
    Calculate Mean Reciprocal Rank across multiple questions.

    Each question's retrieved results are compared with its
    corresponding set of relevant passage IDs.
    """

    if len(retrieved_results) != len(relevant_ids):
        raise ValueError(
            "Each question must have a corresponding set of relevant IDs."
        )

    if not retrieved_results:
        return 0.0

    reciprocal_ranks = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(retrieved_results, relevant_ids)
    ]

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def evaluate_retrieval(retrieved_results, relevant_ids, k_values=None):
    """
    Evaluate retrieval results using Recall@K and MRR.

    Args:
        retrieved_results: List of retrieved chunk ID lists,
                           one list per evaluation question.
        relevant_ids: List of relevant chunk ID lists,
                      one list per evaluation question.
        k_values: List of K values for Recall@K.

    Returns:
        Dictionary containing average Recall@K and MRR.
    """

    if len(retrieved_results) != len(relevant_ids):
        raise ValueError(
            "Each question must have a corresponding set of relevant IDs."
        )

    if k_values is None:
        k_values = [1, 3, 5]

    if any(not isinstance(k, int) or k <= 0 for k in k_values):
        raise ValueError("All K values must be positive integers.")

    if not retrieved_results:
        return {
            **{f"recall@{k}": 0.0 for k in k_values},
            "mrr": 0.0
        }

    recall_scores = {}

    for k in k_values:
        scores = [
            recall_at_k(retrieved, relevant, k)
            for retrieved, relevant in zip(retrieved_results, relevant_ids)
        ]

        recall_scores[f"recall@{k}"] = sum(scores) / len(scores)

    recall_scores["mrr"] = mean_reciprocal_rank(
        retrieved_results,
        relevant_ids
    )

    return recall_scores
