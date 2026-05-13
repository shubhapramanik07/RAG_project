# app.py

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
import tempfile
import os

# -----------------------------
# Load Environment Variables
# -----------------------------
load_dotenv()

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

# -----------------------------
# Session State
# -----------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "answer" not in st.session_state:
    st.session_state.answer = ""

if "chunks" not in st.session_state:
    st.session_state.chunks = []

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.title("📚 Upload PDF")

    uploaded_file = st.file_uploader(
        label="Choose a PDF File",
        type=["pdf"],
        accept_multiple_files=False
    )

    process_button = st.button(
        label="Process PDF",
        use_container_width=True
    )

    st.divider()

    st.subheader("⚙️ Settings")

    chunk_size = st.selectbox(
        label="Chunk Size",
        options=[200, 500, 1000],
        index=1
    )

    chunk_overlap = st.selectbox(
        label="Chunk Overlap",
        options=[20, 50, 100],
        index=1
    )

# -----------------------------
# Main Title
# -----------------------------
st.title("🤖 RAG PDF Assistant")

st.markdown(
    "Upload a PDF and ask questions based on its content."
)

# -----------------------------
# Process PDF
# -----------------------------
if process_button:

    if uploaded_file is None:
        st.error("Please upload a PDF file.")

    else:
        try:

            with st.spinner("Processing PDF..."):

                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(uploaded_file.read())
                    temp_pdf_path = temp_file.name

                # Load PDF
                loader = PyPDFLoader(temp_pdf_path)
                docs = loader.load()

                # Split Text
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )

                chunks = splitter.split_documents(docs)

                # Embeddings
                embedding_model = HuggingFaceEmbeddings()

                # Vector DB
                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                    persist_directory="chroma_db"
                )

                # Store in session
                st.session_state.vectorstore = vectorstore

                # Remove temp file
                os.remove(temp_pdf_path)

            st.success("PDF processed successfully!")

        except Exception as error:
            st.error(f"Error: {error}")

# -----------------------------
# Query Section
# -----------------------------
left_col, right_col = st.columns([2, 1])

with left_col:

    user_query = st.text_input(
        label="Ask Your Question",
        placeholder="Example: What is this document about?"
    )

    ask_button = st.button(
        label="Get Answer",
        use_container_width=True
    )

    if ask_button:

        if st.session_state.vectorstore is None:
            st.error("Please upload and process a PDF first.")

        elif not user_query.strip():
            st.error("Please enter a question.")

        else:
            try:

                with st.spinner("Generating answer..."):

                    retriever = st.session_state.vectorstore.as_retriever(
                        search_type="mmr",
                        search_kwargs={
                            "k": 4,
                            "fetch_k": 10,
                            "lambda_mult": 0.5
                        }
                    )

                    docs = retriever.invoke(user_query)

                    context = "\n\n".join(
                        [doc.page_content for doc in docs]
                    )

                    st.session_state.chunks = [
                        doc.page_content for doc in docs
                    ]

                    # LLM
                    llm = ChatMistralAI(
                        model="mistral-small-latest"
                    )

                    # Prompt
                    prompt = ChatPromptTemplate.from_messages(
                        [
                            (
                                "system",
                                """
You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
                            ),
                            (
                                "human",
                                """
Context:
{context}

Question:
{question}
"""
                            )
                        ]
                    )

                    final_prompt = prompt.invoke(
                        {
                            "context": context,
                            "question": user_query
                        }
                    )

                    response = llm.invoke(final_prompt)

                    st.session_state.answer = response.content

                st.success("Answer generated successfully!")

            except Exception as error:
                st.error(f"Error: {error}")

    # -----------------------------
    # Answer Area
    # -----------------------------
    if st.session_state.answer:

        st.subheader("🧠 AI Answer")

        st.write(st.session_state.answer)

# -----------------------------
# Retrieved Chunks
# -----------------------------
with right_col:

    st.subheader("📄 Retrieved Context")

    if st.session_state.chunks:

        for index, chunk in enumerate(
            st.session_state.chunks,
            start=1
        ):

            with st.expander(f"Chunk {index}"):

                st.write(chunk)

    else:
        st.info("Retrieved chunks will appear here.")