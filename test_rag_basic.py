from src.document_loader import load_and_split_pdf
from src.vector_store import create_vector_store
import os

print("=== Starting Basic RAG Test ===\n")

# 1. Load Resume
print("Loading Resume...")
resume_chunks = load_and_split_pdf("data/resume.pdf", source_name="Resume")
print(f"Resume split into {len(resume_chunks)} chunks")

# 2. Load Job Description
print("Loading Job Description...")
jd_chunks = load_and_split_pdf("data/jd1.pdf", source_name="Job Description")
print(f"JD split into {len(jd_chunks)} chunks")

# 3. Combine all chunks
all_chunks = resume_chunks + jd_chunks
print(f"\nTotal chunks: {len(all_chunks)}")

# 4. Create Vector Store
print("\nCreating vector store (this may take 20-40 seconds first time)...")
vectorstore = create_vector_store(all_chunks, persist_directory="chroma_db")
print("Vector store created successfully!")

# 5. Quick retrieval test
print("\n=== Testing Retrieval ===")
query = "What are the key skills required?"
results = vectorstore.similarity_search(query, k=3)

for i, doc in enumerate(results, 1):
    print(f"\n--- Result {i} ---")
    print(f"Source: {doc.metadata.get('source')}")
    print(f"Content: {doc.page_content[:300]}...")

print("\n=== Basic RAG Test Completed Successfully ===")