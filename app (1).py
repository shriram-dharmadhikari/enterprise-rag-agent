
import gradio as gr

from rag_engine import EnterpriseRAG


print("Starting Enterprise RAG application...")

# Initialize the RAG engine once
rag_engine = EnterpriseRAG()


def ingest_documents(files):
    """Handle uploaded documents."""

    if not files:
        return "Please upload at least one document."

    try:
        result = rag_engine.ingest_documents(files)

        return result["message"]

    except Exception as error:
        print(f"Document ingestion error: {error}")

        return f"Document processing failed: {error}"


def answer_question(query):
    """Handle user questions."""

    if not query or not query.strip():
        return "Please enter a question.", []

    try:
        result = rag_engine.ask(query)

        answer = result["answer"]
        sources = result["sources"]

        return answer, sources

    except Exception as error:
        print(f"Question answering error: {error}")

        return (
            "An error occurred while processing your question.",
            []
        )


# Build Gradio interface
with gr.Blocks(title="Enterprise RAG Agent") as interface:

    gr.Markdown(
        """
        # Enterprise RAG Knowledge Assistant

        Upload company documents and ask questions.
        Answers are generated using retrieved document context.
        """
    )

    with gr.Tab("Document Management"):

        gr.Markdown("### Upload your enterprise documents")

        file_upload = gr.File(
            label="Upload PDF, TXT or DOCX files",
            file_count="multiple",
            file_types=[".pdf", ".txt", ".docx"],
            type="filepath"
        )

        upload_button = gr.Button(
            "Process and Index Documents",
            variant="primary"
        )

        ingestion_status = gr.Textbox(
            label="Processing Status",
            interactive=False
        )

        upload_button.click(
            fn=ingest_documents,
            inputs=file_upload,
            outputs=ingestion_status
        )

    with gr.Tab("Knowledge Assistant"):

        gr.Markdown("### Ask questions about your documents")

        question_input = gr.Textbox(
            label="Your Question",
            placeholder="Ask something about your uploaded documents...",
            lines=3
        )

        ask_button = gr.Button(
            "Generate Answer",
            variant="primary"
        )

        answer_output = gr.Markdown(
            label="Generated Answer"
        )

        source_output = gr.JSON(
            label="Retrieved Sources"
        )

        ask_button.click(
            fn=answer_question,
            inputs=question_input,
            outputs=[
                answer_output,
                source_output
            ]
        )

    gr.Markdown(
        """
        ---
        **Technology:** Python · Gradio · FAISS ·
        Sentence Transformers · Hugging Face Transformers

        **Note:** This is a demonstration application.
        Do not upload confidential enterprise documents.
        """
    )


if __name__ == "__main__":
    interface.launch()
