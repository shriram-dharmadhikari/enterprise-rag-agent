
from document_processor import process_uploaded_files
from vector_store import VectorStore
from answer_generator import AnswerGenerator


class EnterpriseRAG:
    def __init__(self):
        print("Initializing Enterprise RAG Engine...")
        self.vector_store = VectorStore()
        self.answer_generator = AnswerGenerator()
        self.is_ready = False
        print("Enterprise RAG Engine initialized.")

    def ingest_documents(self, file_paths):
        documents = process_uploaded_files(file_paths)
        indexed_count = self.vector_store.build_index(documents)
        self.is_ready = True

        return {
            "status": "success",
            "document_count": len(file_paths),
            "chunk_count": indexed_count,
            "message": (
                f"Successfully processed {len(file_paths)} "
                f"file(s) into {indexed_count} searchable chunks."
            )
        }

    def ask(self, query):
        if not self.is_ready:
            return {
                "answer": "Please upload documents before asking questions.",
                "sources": []
            }

        if not query or not query.strip():
            return {
                "answer": "Please enter a valid question.",
                "sources": []
            }

        retrieved_documents = self.vector_store.search(
            query=query,
            top_k=2
        )

        if not retrieved_documents:
            return {
                "answer": (
                    "The uploaded documents do not contain "
                    "sufficient information."
                ),
                "sources": []
            }

        if retrieved_documents[0]["similarity"] < 0.47:
            return {
                "answer": (
                    "The uploaded documents do not contain "
                    "sufficient information to answer this question."
                ),
                "sources": []
            }

        answer = self.answer_generator.generate(
            query,
            retrieved_documents
        )

        sources = []

        for document in retrieved_documents:
            source = {
                "filename": document["source"],
                "page": document["page"],
                "chunk": document["chunk"],
                "similarity": round(document["similarity"], 3)
            }
            sources.append(source)

        return {
            "answer": answer,
            "sources": sources
        }
