# Enterprise RAG Agent

A document-grounded AI knowledge assistant built using Python, Retrieval-Augmented Generation (RAG), FAISS, Sentence Transformers, Hugging Face Transformers, and Gradio.

The application allows users to upload business documents and ask natural-language questions. It retrieves relevant document passages and uses an open-source language model to generate context-based answers.

## Project Overview

Traditional document search requires users to manually locate relevant information. This project demonstrates how semantic retrieval and language models can work together to make document-based knowledge access easier.

## Key Features

- **Multi-format Document Ingestion:** Supports PDF, TXT, and DOCX files.
- **Text Extraction:** Extracts readable text from uploaded documents.
- **Text Chunking:** Splits documents into smaller overlapping text segments.
- **Semantic Embeddings:** Uses Sentence Transformers to generate document embeddings.
- **Vector Search:** Uses FAISS for similarity-based retrieval.
- **Answer Generation:** Uses Google FLAN-T5-base through Hugging Face Transformers.
- **Source Identification:** Displays source filenames, page numbers where available, chunk identifiers, and similarity scores.
- **Basic Relevance Filtering:** Rejects questions when the highest retrieval score is below a configured threshold.

## Architecture

1. Users upload PDF, TXT, or DOCX documents.
2. The document processor extracts readable text.
3. Extracted text is divided into overlapping chunks.
4. Sentence Transformers generates normalized embeddings.
5. FAISS indexes the embeddings.
6. A user submits a natural-language question.
7. The system retrieves the most relevant document chunks.
8. Retrieved context is passed to FLAN-T5-base.
9. The generated answer and retrieved source information are displayed.

## Technology Stack

- Python
- Gradio
- FAISS
- Sentence Transformers
- all-MiniLM-L6-v2
- Hugging Face Transformers
- Google FLAN-T5-base
- PyPDF
- python-docx
- NumPy

## Project Structure

```text
enterprise-rag-agent/
├── app.py
├── rag_engine.py
├── answer_generator.py
├── vector_store.py
├── document_processor.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/shriram-dharmadhikari/enterprise-rag-agent.git
cd enterprise-rag-agent
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

## Deployment

The application is deployed on Hugging Face Spaces.

**Live Demo:** https://huggingface.co/spaces/shriram-ai/Enterprise-Rag-Agent

## Validation

The application has been tested with a sample company policy document.

**Supported question:**

Question: How many paid leaves are employees entitled to per year?

Expected result: 20.

**Unsupported question:**

Question: What is the company's maternity leave policy?

Expected result: The uploaded documents do not contain sufficient information.

Both test cases passed during manual validation.

## Current Limitations

- Scanned PDFs requiring OCR are not supported.
- DOCX table extraction is not currently implemented.
- The FAISS index is stored in memory and is not persistent across application restarts.
- Documents are shared through a single application-level index, not isolated by user.
- The retrieval threshold is provisional and has only been manually tested on a small sample.
- Answer quality depends on retrieval relevance and the capabilities of FLAN-T5-base.
- The application is a demonstration prototype, not a production-ready enterprise deployment.

## Future Improvements

- Persistent vector database storage.
- User-specific document isolation.
- Retrieval evaluation metrics.
- Improved hallucination detection.
- Conversational memory.
- Advanced document parsing and OCR.
- Authentication and document management.
- Agentic workflows and tool integration.

---

**Author:** Shriram Dharmadhikari

**Project Category:** Generative AI | RAG | NLP | Semantic Search
