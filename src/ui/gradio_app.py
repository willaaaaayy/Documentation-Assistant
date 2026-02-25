"""
Gradio interface for Documentation Assistant.
Provides a chat-style interface for asking questions.
"""

import time
from typing import Optional

import gradio as gr
from loguru import logger

from config import settings
from src.models.embeddings import EmbeddingModel
from src.models.llm import LLMGenerator
from src.retrieval.reranker import ReRanker
from src.retrieval.retriever import Retriever


class ChatState:
    """State for the chat interface."""

    def __init__(self):
        self.embedding_model: Optional[EmbeddingModel] = None
        self.llm_generator: Optional[LLMGenerator] = None
        self.retriever: Optional[Retriever] = None
        self.reranker: Optional[ReRanker] = None
        self.history: list[dict] = []

    def initialize(self) -> bool:
        """Initialize components."""
        try:
            # Initialize embedding model
            self.embedding_model = EmbeddingModel(
                model_name=settings.embedding_model_name,
                cache_dir=str(settings.models_cache_dir),
                device=settings.llm_device,
            )

            # Initialize LLM
            self.llm_generator = LLMGenerator(
                model_name=settings.llm_model_name,
                cache_dir=str(settings.models_cache_dir),
                device=settings.llm_device,
                max_new_tokens=settings.llm_max_new_tokens,
                temperature=settings.llm_temperature,
                top_p=settings.llm_top_p,
            )

            # Initialize retriever
            self.retriever = Retriever(
                embedding_model=self.embedding_model,
                top_k=settings.retrieval_top_k,
            )

            # Load index if exists
            index_path = settings.index_dir
            if (index_path / "index.faiss").exists():
                self.retriever.load_index(index_path)
                logger.info(f"Loaded index from {index_path}")
            else:
                logger.warning(f"Index not found at {index_path}")
                return False

            # Initialize reranker if enabled
            if settings.use_reranker:
                self.reranker = ReRanker(
                    model_name=settings.reranker_model_name,
                    cache_dir=str(settings.models_cache_dir),
                    device=settings.llm_device,
                )

            return True

        except Exception as e:
            logger.error(f"Failed to initialize: {e}")
            return False


# Global state
state: Optional[ChatState] = None


def get_state() -> ChatState:
    """Get or create the chat state."""
    global state
    if state is None:
        state = ChatState()
        state.initialize()
    return state


def format_sources(sources: list[dict]) -> str:
    """Format sources for display."""
    if not sources:
        return ""
    
    formatted = "\n\n📚 **Sources:**\n"
    for i, source in enumerate(sources, 1):
        title = source.get("title", "Unknown")
        url = source.get("url", "")
        score = source.get("score", 0)
        formatted += f"{i}. [{title}]({url}) (relevance: {score:.2f})\n"
    
    return formatted


def respond(
    message: str,
    history: list,
    use_reranker: bool = True,
    top_k: int = 5,
) -> str:
    """
    Respond to a user message.
    
    Args:
        message: User message
        history: Chat history
        use_reranker: Whether to use reranking
        top_k: Number of documents to retrieve
        
    Returns:
        Assistant response
    """
    try:
        chat_state = get_state()
        
        if chat_state.retriever is None or chat_state.retriever.index is None:
            return "⚠️ The system is not ready. Please build the index first by running `python -m src.pipelines.build_index`"
        
        # Retrieve documents
        start_time = time.time()
        context, documents = chat_state.retriever.get_context(
            query=message,
            top_k=top_k,
            max_tokens=2000,
        )
        retrieval_time = time.time() - start_time
        
        # Re-rank if enabled
        if use_reranker and chat_state.reranker and documents:
            doc_dicts = [
                {
                    "text": doc.text,
                    "title": doc.title,
                    "source_url": doc.source_url,
                    "section": doc.section,
                }
                for doc in documents
            ]
            reranked = chat_state.reranker.rerank(message, doc_dicts, top_k=min(5, len(doc_dicts)))
            # Update documents
            reranked_urls = [d.get("source_url") for d in reranked]
            documents = [doc for doc in documents if doc.source_url in reranked_urls][:len(reranked)]
            context = "\n\n---\n\n".join(
                f"[{doc.title}]\n{doc.text}" for doc in documents
            )
        
        # Generate answer
        gen_start = time.time()
        result = chat_state.llm_generator.generate_rag_response(
            question=message,
            context=context,
        )
        gen_time = time.time() - gen_start
        
        # Format response
        response = result.text
        
        # Add sources
        sources = [
            {
                "title": doc.title,
                "url": doc.source_url,
                "score": doc.score,
            }
            for doc in documents[:5]
        ]
        response += format_sources(sources)
        
        # Add timing info
        total_time = time.time() - start_time
        response += f"\n\n⏱️ *Retrieval: {retrieval_time:.2f}s, Generation: {gen_time:.2f}s, Total: {total_time:.2f}s*"
        
        return response
        
    except Exception as e:
        logger.error(f"Error responding: {e}")
        return f"❌ An error occurred: {str(e)}"


# Example questions
EXAMPLE_QUESTIONS = [
    "How do I use pipeline for text classification?",
    "What is the difference between AutoModel and BertModel?",
    "How can I fine-tune a transformer model?",
    "What is tokenization and how does it work?",
    "How do I save and load a model?",
]


def create_interface() -> gr.Blocks:
    """Create the Gradio interface."""
    
    with gr.Blocks(
        title="Documentation Assistant",
        theme=gr.themes.Soft(),
        css="""
        .chatbot { height: 500px; }
        .sources { font-size: 0.9em; color: #666; }
        """,
    ) as interface:
        
        gr.Markdown(
            """
            # 🤗 Documentation Assistant
            
            Ask questions about Hugging Face Transformers documentation and get instant answers!
            
            This RAG-based system retrieves relevant documentation and generates accurate responses.
            """
        )
        
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Chat",
                    show_label=False,
                    height=500,
                    show_copy_button=True,
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        label="Your question",
                        placeholder="Ask a question about Transformers...",
                        show_label=False,
                        scale=9,
                    )
                    submit_btn = gr.Button("Send", scale=1, variant="primary")
                
                with gr.Row():
                    clear_btn = gr.Button("Clear Chat", variant="secondary")
                    
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Settings")
                
                use_reranker = gr.Checkbox(
                    label="Use Re-ranker",
                    value=True,
                    info="Improve relevance with cross-encoder",
                )
                
                top_k = gr.Slider(
                    label="Documents to retrieve",
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    info="Number of documents to retrieve",
                )
                
                gr.Markdown("### 💡 Example Questions")
                
                for question in EXAMPLE_QUESTIONS:
                    gr.Button(
                        question,
                        variant="secondary",
                        size="sm",
                    ).click(
                        lambda q=question: q,
                        outputs=[msg],
                    )
        
        # Chat logic
        def user_message(user_message, history):
            return "", history + [[user_message, None]]
        
        def bot_message(history, use_rerank, k):
            if history and history[-1][1] is None:
                user_msg = history[-1][0]
                bot_response = respond(user_msg, history, use_rerank, k)
                history[-1][1] = bot_response
            return history
        
        # Event handlers
        msg.submit(
            user_message,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot],
            queue=False,
        ).then(
            bot_message,
            inputs=[chatbot, use_reranker, top_k],
            outputs=[chatbot],
        )
        
        submit_btn.click(
            user_message,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot],
            queue=False,
        ).then(
            bot_message,
            inputs=[chatbot, use_reranker, top_k],
            outputs=[chatbot],
        )
        
        clear_btn.click(
            lambda: ([], ""),
            outputs=[chatbot, msg],
        )
        
        gr.Markdown(
            """
            ---
            **Note:** This system uses RAG (Retrieval-Augmented Generation) with:
            - 📚 FAISS vector index for document retrieval
            - 🧠 TinyLlama for answer generation
            - 🔄 Cross-encoder for re-ranking (optional)
            
            Built with ❤️ using FastAPI, Gradio, and Hugging Face Transformers.
            """
        )
    
    return interface


def main():
    """Run the Gradio interface."""
    interface = create_interface()
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()