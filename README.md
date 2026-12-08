
# Chat with Multiple PDFs 📚

## Project Overview

Chat with Multiple PDFs is a RAG-based application
that allows users to upload multiple PDF documents
and ask questions about their content.

The application retrieves relevant text chunks
and generates answers using an LLM.

## Features

- Upload multiple PDF files
- Extract PDF text
- Split text into chunks
- Generate embeddings
- Store embeddings using FAISS
- Retrieve relevant chunks
- Generate answers using Groq LLM
- Display source filename and page number

## Technologies Used

- Python
- Streamlit
- LangChain
- FAISS
- Hugging Face Embeddings
- Groq API
- PyPDF

## Architecture

PDF Upload
    ↓
Text Extraction
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
FAISS Vector Database
    ↓
Question Retrieval
    ↓
LLM Answer Generation
    ↓
Answer with Sources

## Installation

1. Clone the repository:

   git clone YOUR_GITHUB_REPOSITORY_URL

2. Open the project folder:

   cd chat-with-pdfs

3. Create virtual environment:

   python -m venv venv

4. Install dependencies:

   pip install -r requirements.txt

5. Create a .env file:

   GROQ_API_KEY=your_api_key

6. Run application:

   streamlit run app.py

## How It Works

1. User uploads multiple PDFs.
2. Application extracts PDF text.
3. Text is divided into chunks.
4. Embeddings are generated.
5. FAISS stores the vectors.
6. User asks a question.
7. Relevant chunks are retrieved.
8. Groq generates the answer.
9. Application displays answer and sources.

## Future Improvements

- Chat history
- OCR support
- Persistent vector database
- Better source citations
- Document deletion
- Improved retrieval accuracy

## Author

Kratika Agrawal
