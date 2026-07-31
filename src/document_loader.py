from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document

def load_and_split_pdf(file_path: str, source_name: str) -> List[Document]:
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = source_name

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,               # smaller chunks
        chunk_overlap=100,
        separators=["\n\n", "\n", "•", "|", " "],
        length_function=len,
    )

    chunks = text_splitter.split_documents(documents)
    return chunks