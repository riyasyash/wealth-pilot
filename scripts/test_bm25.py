from app.services.semantic_index import (
    SemanticIndexConfig,
    SemanticIndexStore,
)

with SemanticIndexStore(SemanticIndexConfig()) as store:
    queries = [
        "What is the minimum DSCR for textile sector borrowers?",
        "What is the disparate impact threshold?",
        "Which bank statement continuity gaps require review?",
        "Which loan applications require mandatory human sign-off?",
    ]

    for query in queries:
        results = store.search_bm25(query, limit=5)

        print(f"\nQuery: {query}")
        for result in results:
            print(
                result.payload["document_id"],
                result.score,
                result.payload["content"][:160],
            )