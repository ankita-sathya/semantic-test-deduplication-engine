import json

def vector_similarity(v1, v2):
    """Calculate cosine similarity between two vectors."""
    dot_product = sum(p*q for p,q in zip(v1, v2))
    norm_v1 = sum(p**2 for p in v1) ** 0.5
    norm_v2 = sum(q**2 for q in v2) ** 0.5
    return dot_product / (norm_v1 * norm_v2)

def deduplicate_tests(tests, threshold=0.8):
    """Deduplicate tests based on vector similarity."""
    unique_tests = []
    for test in tests:
        if not any(vector_similarity(test['embedding'], u['embedding']) > threshold for u in unique_tests):
            unique_tests.append(test)
    return unique_tests

def extract_embeddings(tests):
    """Extract embeddings from tests."""
    return [{'id': t['id'], 'embedding': t['embedding']} for t in tests]

def demo() -> dict:
    """Run the deduplication engine on small sample data."""
    tests = [
        {'id': 1, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 2, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 3, 'embedding': [0.4, 0.5, 0.6]}
    ]
    embeddings = extract_embeddings(tests)
    unique_tests = deduplicate_tests(embeddings)
    return {'unique_tests': unique_tests}

if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
