# Document Intelligence RAG with Groq (Zero-Cost LLM)

A production-grade RAG + OCR pipeline for intelligent document processing. Upload PDFs or scanned images, ask questions in natural language, and extract structured data.

## Features

- **OCR**: Extracts text from native PDFs and scanned documents (Tesseract, English + German)
- **RAG Q&A**: Ask questions about your documents with source citations
- **Structured Extraction**: Automatically finds dates, amounts, emails, IBANs, invoice numbers
- **Bilingual**: Handles both German and English documents

## Tech Stack

- Python, LangChain, FAISS, Hugging Face sentence-transformers
- Groq API (Llama 3.1) — completely free, no GPU needed
- FastAPI backend + Streamlit frontend
- Tesseract OCR for scanned documents
- Dockerized for one-command deployment

## Quick Start
```bash
git clone https://github.com/GouravJr/rag-document-intelligence.git
cd rag-document-intelligence
pip install -r requirements.txt
cp .env.example .env
# Add your free Groq API key from https://console.groq.com
uvicorn app.main:app --reload
```

## Full Repository

For complete source code, setup instructions, and architecture diagram:

**[github.com/GouravJr/rag-document-intelligence](https://github.com/GouravJr/rag-document-intelligence)**

## Author

**Gourav Srinivasalu** — M.Sc. AI Engineering @ Universität Passau
