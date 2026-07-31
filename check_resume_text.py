from src.document_loader import load_and_split_pdf

print("=== Full text extracted from your Resume ===\n")

chunks = load_and_split_pdf("data/resume.pdf", source_name="Resume")

for i, chunk in enumerate(chunks, 1):
    print(f"------ Chunk {i} ------")
    print(chunk.page_content)
    print()