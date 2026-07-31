from src.rag_chain import create_rag_chain

print("Creating RAG chain...\n")
rag_chain = create_rag_chain()

questions = [
    "What are the required skills for this job?",
    "Does the candidate know Python and Machine Learning?",
    "What is the candidate's educational background?"
]

for q in questions:
    print(f"Question: {q}")
    print("-" * 50)
    answer = rag_chain.invoke(q)
    print(answer)
    print("\n" + "="*60 + "\n")