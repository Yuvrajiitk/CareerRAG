from src.rag_chain import create_rag_chain

rag = create_rag_chain()

questions = [
    "What is the candidate's complete educational background including 10th, 12th and B.Tech?",
    "What are the required skills for this job?",
    "Does the candidate know Python and Machine Learning?"
]

for q in questions:
    print(f"\nQuestion: {q}")
    print("-" * 60)
    print(rag(q))
    print("=" * 60)