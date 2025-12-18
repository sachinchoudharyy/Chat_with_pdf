import streamlit as st

from utils.pdf_loader import get_pdf_text
from utils.text_splitter import split_text_into_chunks
from utils.vector_store import create_and_save_vectorstore, load_vectorstore
from utils.qa_chain import get_qa_chain


# Streamlit page config
st.set_page_config(page_title="Chat with PDF", layout="centered")
st.title("📄 Chat with PDF using AI")


# -------------------------------
# User question input
# -------------------------------
user_question = st.text_input("Ask a question about the uploaded PDFs")

if user_question:
    try:
        # Load vector store
        db = load_vectorstore()

        # Retrieve relevant chunks
        docs = db.similarity_search(user_question, k=3)

        # Run QA
        run_qa = get_qa_chain()
        answer = run_qa(docs, user_question)

        # Display answer
        st.subheader("AI Response")
        st.write(answer)

    except Exception as e:
        st.error(f"❌ Error while answering: {str(e)}")


# -------------------------------
# Sidebar: PDF Upload
# -------------------------------
with st.sidebar:
    st.header("📂 Upload PDFs")

    pdf_docs = st.file_uploader(
        "Upload one or more PDF files",
        accept_multiple_files=True
    )

    if st.button("Submit & Process"):
        if not pdf_docs:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing PDFs..."):
                try:
                    raw_text = get_pdf_text(pdf_docs)
                    chunks = split_text_into_chunks(raw_text)
                    create_and_save_vectorstore(chunks)

                    st.success("✅ PDFs processed and indexed successfully.")
                except Exception as e:
                    st.error(f"❌ Error while processing PDFs: {str(e)}")
