from src.vector_store import load_vector_store

vectorstore = load_vector_store("chroma_db")

print("=== Searching for education-related chunks ===\n")

# Try multiple queries
queries = [
    "education",
    "educational background",
    "degree",
    "university",
    "college",
    "B.Tech",
    "graduation"
]

for q in queries:
    print(f"\nQuery: '{q}'")
    print("-" * 40)
    results = vectorstore.similarity_search(q, k=2)
    for i, doc in enumerate(results, 1):
        print(f"Source: {doc.metadata.get('source')}")
        print(doc.page_content[:250])
        print("...")