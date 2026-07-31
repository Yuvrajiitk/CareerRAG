

```markdown
# CareerRAG

A simple RAG-based tool that lets you upload your resume and a job description, then ask questions about them or check how well they match.

I built this as a practical project to understand how Retrieval Augmented Generation actually works end-to-end.

## What it does

- Upload your resume and any job description (PDF)
- Ask questions like “What are my key skills?” or “Does my profile match this JD?”
- Get answers with sources
- Generate a basic match score with skill gaps

## Tech used

- LangChain
- Groq (Llama 3.3)
- ChromaDB
- BM25 + Vector search (hybrid retrieval)
- Streamlit for the interface
- sentence-transformers for embeddings

## How to run it

1. Clone the repo
```bash
git clone https://github.com/Yuvrajiitk/CareerRAG.git
cd CareerRAG
```

2. Create a virtual environment and activate it
```bash
python -m venv venv
venv\Scripts\activate
```

3. Install the requirements
```bash
pip install -r requirements.txt
```

4. Make a `.env` file and add your Groq API key:
```
GROQ_API_KEY=your_key_here
```

5. Start the app
```bash
streamlit run app.py
```

## Project structure

```
CareerRAG/
├── app.py
├── src/
│   ├── document_loader.py
│   ├── vector_store.py
│   └── rag_chain.py
├── requirements.txt
└── README.md
```

## Notes

This is still a work in progress. The match score is generated using the LLM based on retrieved context, so it’s not a traditional rule-based ATS. Retrieval quality can vary depending on how the resume is formatted.
```