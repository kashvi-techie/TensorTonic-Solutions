import math


def retrieve_top_k(query_embedding: list[float], chunks: list[dict], k: int) -> list[dict]:
    """
    Ranks chunks by cosine similarity to the query_embedding and returns copies
    of the top k chunks with an added 'score' field.
    """
    # Precompute the L2 norm (magnitude) of the query vector
    query_norm = math.sqrt(sum(x * x for x in query_embedding))

    scored_chunks = []

    for chunk in chunks:
        chunk_embedding = chunk["embedding"]

        # Handle zero-vector edge cases safely
        if query_norm == 0.0:
            score = 0.0
        else:
            chunk_norm = math.sqrt(sum(y * y for y in chunk_embedding))
            if chunk_norm == 0.0:
                score = 0.0
            else:
                dot_product = sum(x * y for x, y in zip(query_embedding, chunk_embedding))
                score = dot_product / (query_norm * chunk_norm)

        # Create a shallow copy of the chunk to avoid mutating the input
        chunk_copy = dict(chunk)
        chunk_copy["score"] = score
        scored_chunks.append(chunk_copy)

    # Python's Timsort is guaranteed to be stable, preserving original order on ties
    scored_chunks.sort(key=lambda item: item["score"], reverse=True)

    return scored_chunks[:k]
