
import os
import streamlit as st

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load environment variables
load_dotenv()

st.set_page_config(
    page_title="Chat with Multiple PDFs",
    page_icon="📚"
)

st.title("📚 Chat with Multiple PDFs")
st.write("Upload PDFs and ask questions about their content.")

# Initialize session state
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar: PDF upload
st.sidebar.header("Upload PDF Files")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# Process PDFs
if st.sidebar.button("Process PDFs"):

    if not uploaded_files:
        st.sidebar.warning("Please upload PDFs first.")

    else:
        documents = []

        with st.spinner("Reading PDF files..."):

            for pdf in uploaded_files:

                reader = PdfReader(pdf)

                for page_number, page in enumerate(
                    reader.pages, start=1
                ):

                    text = page.extract_text() or ""

                    if text.strip():
                        documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": pdf.name,
                                    "page": page_number
                                }
                            )
                        )

            if not documents:
                st.error("No readable text found in PDFs.")

            else:
                # Split text into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                # Generate embeddings
                embeddings = HuggingFaceEmbeddings(
                    model_name=(
                        "sentence-transformers/"
                        "all-MiniLM-L6-v2"
                    )
                )

                # Store vectors in FAISS
                st.session_state.vector_db = (
                    FAISS.from_documents(
                        chunks,
                        embeddings
                    )
                )

                st.session_state.messages = []

                st.success(
                    f"Successfully processed "
                    f"{len(uploaded_files)} PDF(s) "
                    f"and created {len(chunks)} chunks."
                )


# Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Ask questions
question = st.chat_input("Ask something about your PDFs...")

if question:

    if st.session_state.vector_db is None:

        st.warning("Please upload and process PDFs first.")

    elif not os.getenv("GROQ_API_KEY"):

        st.error("GROQ_API_KEY is missing. Check your .env file.")

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Searching PDFs and generating answer..."):

                # Retrieve relevant chunks
                results = (
                    st.session_state.vector_db
                    .similarity_search_with_score(
                        question,
                        k=4
                    )
                )

                context_parts = []

                for doc, score in results:

                    source = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", "Unknown")

                    context_parts.append(
                        f"Source: {source}, Page: {page}\n"
                        f"Content: {doc.page_content}"
                    )

                context = "\n\n".join(context_parts)

                # Generate answer using Groq
                client = Groq(
                    api_key=os.getenv("GROQ_API_KEY")
                )

                prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the question using ONLY the context below.

If the answer is not available in the context,
say: "The answer was not found in the uploaded PDFs."

Context:
{context}

Question:
{question}

Give a clear and simple answer.
"""

                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.2
                )

                answer = response.choices[0].message.content

                st.markdown(answer)

                # Display sources
                st.subheader("📌 Sources")

                for i, (doc, score) in enumerate(results, 1):

                    source = doc.metadata.get(
                        "source", "Unknown"
                    )

                    page = doc.metadata.get(
                        "page", "Unknown"
                    )

                    with st.expander(f"Source {i}: {source}"):

                        st.write(f"**Filename:** {source}")
                        st.write(f"**Page:** {page}")
                        st.write(doc.page_content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })
