from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from src.vector_store import load_vector_store
from src.document_loader import load_and_split_pdf
from dotenv import load_dotenv

load_dotenv()

def format_docs(docs):
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        content = doc.page_content.strip()
        formatted.append(f"[Source {i}: {source}]\n{content}")
    return "\n\n".join(formatted)

def is_education_query(query: str) -> bool:
    keywords = ["education", "educational", "10th", "12th", "b.tech", "btech", "degree", 
                "university", "college", "marks", "cpi", "cgpa", "percentage", "qualification"]
    query_lower = query.lower()
    return any(k in query_lower for k in keywords)

def get_hybrid_docs(query: str, k: int = 10):
    resume_chunks = load_and_split_pdf("data/resume.pdf", source_name="Resume")
    jd_chunks = load_and_split_pdf("data/jd1.pdf", source_name="Job Description")
    all_chunks = resume_chunks + jd_chunks

    # BM25
    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = k
    bm25_docs = bm25.invoke(query)

    # Vector
    vectorstore = load_vector_store("chroma_db")
    vector_docs = vectorstore.similarity_search(query, k=k)

    # Combine
    seen = set()
    combined = []

    # If it is an education question, first add all resume chunks that look like education
    if is_education_query(query):
        for doc in resume_chunks:
            content_lower = doc.page_content.lower()
            if any(word in content_lower for word in ["b.tech", "class x", "class xii", "academic qualifications", "cpi", "10", "12"]):
                content = doc.page_content.strip()
                if content not in seen:
                    seen.add(content)
                    combined.append(doc)

    # Then add normal hybrid results
    for doc in bm25_docs + vector_docs:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            combined.append(doc)

    return combined[:12]

def create_rag_chain():
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are a precise career assistant.
Answer the question using ONLY the context below.
If the information exists, give a complete and clear answer.
If it does not exist, say "I could not find this information in the provided documents."

Context:
{context}

Question: {question}

Answer:
""")

    def rag_chain(question: str):
        docs = get_hybrid_docs(question)
        context = format_docs(docs)
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"context": context, "question": question})

    return rag_chain