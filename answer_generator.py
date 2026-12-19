
from transformers import pipeline


class AnswerGenerator:
    def __init__(self, model_name="google/flan-t5-base"):
        print("Loading FLAN-T5 answer generation model...")

        self.generator = pipeline(
            task="text2text-generation",
            model=model_name,
            device=-1
        )

        print("Answer generation model loaded successfully.")

    def generate(self, query, retrieved_documents):
        if not retrieved_documents:
            return "The uploaded documents do not contain sufficient information."

        context_parts = []

        for document in retrieved_documents:
            source = document.get("source", "Unknown")
            page = document.get("page")
            page_info = f", page {page}" if page else ""

            context_parts.append(
                f"Source: {source}{page_info}\nContent: {document['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are an enterprise knowledge assistant.
Answer using only the supplied context.
Do not invent facts or use outside knowledge.
If the answer is missing, say:
The uploaded documents do not contain sufficient information.

Context:
{context}

Question:
{query}

Answer:
"""

        result = self.generator(
            prompt,
            max_new_tokens=160,
            do_sample=False,
            truncation=True
        )

        answer = result[0]["generated_text"].strip()

        if not answer:
            return "The uploaded documents do not contain sufficient information."

        return answer
