from langchain_community.retrievers import BM25Retriever
from src.vector_store import load_vector_store
from src.document_loader import load_and_split_pdf

print("=== Stable Hybrid Check (Manual Combination) ===\n")

# 1. Vector Retriever
vectorstore = load_vector_store("chroma_db")
vector_docs = vectorstore.similarity_search(
    "educational background 10th 12th B.Tech marks university degree", k=6
)

# 2. BM25 Retriever
resume_chunks = load_and_split_pdf("data/resume.pdf", source_name="Resume")
jd_chunks = load_and_split_pdf("data/jd1.pdf", source_name="Job Description")
all_chunks = resume_chunks + jd_chunks

bm25 = BM25Retriever.from_documents(all_chunks)
bm25.k = 6
bm25_docs = bm25.invoke("educational background 10th 12th B.Tech marks university degree")

# 3. Combine and remove duplicates
seen = set()
combined = []

for doc in bm25_docs + vector_docs:
    content = doc.page_content.strip()
    if content not in seen:
        seen.add(content)
        combined.append(doc)

print(f"Total unique chunks retrieved: {len(combined)}\n")

for i, doc in enumerate(combined, 1):
    print(f"------ Result {i} | Source: {doc.metadata.get('source')} ------")
    print(doc.page_content)
    print()