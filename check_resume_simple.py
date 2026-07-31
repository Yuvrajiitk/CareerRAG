from langchain_community.document_loaders import PyPDFLoader

print("Loading resume...")
loader = PyPDFLoader("data/resume.pdf")
pages = loader.load()

print(f"\nTotal pages in resume: {len(pages)}")
print("\n===== FIRST PAGE TEXT =====\n")
print(pages[0].page_content[:1500])