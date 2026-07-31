import streamlit as st
import os
from src.document_loader import load_and_split_pdf
from src.vector_store import create_vector_store
from src.rag_chain import create_rag_chain

st.set_page_config(page_title="CareerRAG", page_icon="📄", layout="wide")

st.title("CareerRAG – Resume & Job Description Assistant")
st.markdown("Upload your Resume and Job Description, then ask questions or analyze the match.")

# Sidebar
with st.sidebar:
    st.header("Upload Documents")
    resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    jd_file = st.file_uploader("Upload Job Description (PDF)", type=["pdf"])
    process_button = st.button("Process Documents", type="primary")

os.makedirs("data", exist_ok=True)

if process_button:
    if resume_file is None or jd_file is None:
        st.sidebar.error("Please upload both Resume and Job Description.")
    else:
        with st.spinner("Processing documents..."):
            resume_path = "data/resume.pdf"
            jd_path = "data/jd1.pdf"

            with open(resume_path, "wb") as f:
                f.write(resume_file.getbuffer())
            with open(jd_path, "wb") as f:
                f.write(jd_file.getbuffer())

            resume_chunks = load_and_split_pdf(resume_path, source_name="Resume")
            jd_chunks = load_and_split_pdf(jd_path, source_name="Job Description")
            all_chunks = resume_chunks + jd_chunks

            create_vector_store(all_chunks, persist_directory="chroma_db")

            st.session_state.messages = []
            st.session_state.chain_ready = True
            st.sidebar.success("Documents processed successfully!")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chain_ready" not in st.session_state:
    st.session_state.chain_ready = os.path.exists("chroma_db")

if st.session_state.chain_ready:
    st.success("System is ready.")

    @st.cache_resource
    def load_chain():
        return create_rag_chain()

    rag_chain = load_chain()

    # ========== MATCH ANALYSIS SECTION ==========
    st.subheader("Match Analysis (ATS-style)")
    if st.button("Analyze Match Score", type="primary"):
        with st.spinner("Analyzing match between Resume and Job Description..."):
            match_prompt = """
            Compare the candidate's Resume with the Job Description and provide a structured analysis.

            Give the output in exactly this format:

            **Overall Match Score:** XX/100

            **Skills Present:**
            - skill1
            - skill2

            **Skills Missing or Weak:**
            - skill1
            - skill2

            **Summary:**
            Write 3-5 lines explaining the match quality, strengths, and main gaps.
            """
            result = rag_chain(match_prompt)
            st.markdown(result)

    st.divider()

    # ========== CHAT SECTION ==========
    st.subheader("Ask Questions")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the resume or job description..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = rag_chain(prompt)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

else:
    st.info("Please upload both Resume and Job Description in the sidebar, then click **Process Documents**.")