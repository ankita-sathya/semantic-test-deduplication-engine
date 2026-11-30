from src.main import vector_similarity, deduplicate_tests, extract_embeddings, demo

def test_vector_similarity():
    v1 = [0.1, 0.2, 0.3]
    v2 = [0.1, 0.2, 0.3]
    assert vector_similarity(v1, v2) == 1.0

def test_deduplicate_tests():
    tests = [
        {'id': 1, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 2, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 3, 'embedding': [0.4, 0.5, 0.6]}
    ]
    unique_tests = deduplicate_tests(tests)
    assert len(unique_tests) == 2

def test_extract_embeddings():
    tests = [
        {'id': 1, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 2, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 3, 'embedding': [0.4, 0.5, 0.6]}
    ]
    embeddings = extract_embeddings(tests)
    assert embeddings == [
        {'id': 1, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 2, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 3, 'embedding': [0.4, 0.5, 0.6]}
    ]

def test_demo():
    result = demo()
    expected = [
        {'id': 1, 'embedding': [0.1, 0.2, 0.3]},
        {'id': 3, 'embedding': [0.4, 0.5, 0.6]}
    ]
    assert result == {'unique_tests': expected}
