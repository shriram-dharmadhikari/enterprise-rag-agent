
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStore:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.dimension = None

    def build_index(self, documents):
        """Generate embeddings and build a FAISS index."""

        if not documents:
            raise ValueError("No documents provided for indexing.")

        texts = [
            document["text"]
            for document in documents
        ]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        self.dimension = embeddings.shape[1]

        # Inner product on normalized vectors = cosine similarity
        self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)

        self.documents = documents

        return len(documents)

    def search(self, query, top_k=4):
        """Retrieve the most relevant document chunks."""

        if self.index is None:
            raise RuntimeError(
                "Vector index has not been initialized."
            )

        if not query or not query.strip():
            return []

        query_embedding = self.model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        actual_k = min(top_k, len(self.documents))

        scores, indices = self.index.search(
            query_embedding,
            actual_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            document = self.documents[int(index)]

            results.append({
                "text": document["text"],
                "source": document["source"],
                "page": document["page"],
                "chunk": document["chunk"],
                "similarity": float(score)
            })

        return results
