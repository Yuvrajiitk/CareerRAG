from src.rag_chain import get_hybrid_docs, format_docs

query = "What is the candidate's complete educational background including 10th, 12th and B.Tech?"

print("=== Docs retrieved for education query ===\n")
docs = get_hybrid_docs(query, k=10)

print(f"Number of docs: {len(docs)}\n")

for i, doc in enumerate(docs, 1):
    print(f"------ Doc {i} | {doc.metadata.get('source')} ------")
    print(doc.page_content)
    print()

print("\n\n===== FORMATTED CONTEXT THAT GOES TO LLM =====\n")
print(format_docs(docs))