"""
LLM generator for text generation.
Uses TinyLlama for efficient local inference.
"""

import gc
from dataclasses import dataclass
from typing import Optional

import torch
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


@dataclass
class GenerationResult:
    """Result of text generation."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    latency_ms: float


class LLMGenerator:
    """
    LLM generator using TinyLlama.
    
    Optimized for 8GB RAM with efficient memory management.
    """

    # Default prompt template for RAG
    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant for Hugging Face Transformers documentation.
Answer the question based only on the provided context.
If the context does not contain the answer, say so politely.
Be concise and accurate."""

    DEFAULT_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer:"""

    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        cache_dir: str = "models_cache",
        device: str = "cpu",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        load_in_8bit: bool = False,
    ):
        """
        Initialize the LLM generator.
        
        Args:
            model_name: Name of the model to use
            cache_dir: Directory to cache the model
            device: Device to run on ('cpu', 'cuda', 'mps')
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            load_in_8bit: Whether to load in 8-bit mode (requires bitsandbytes)
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.load_in_8bit = load_in_8bit
        
        # Model components (lazy loaded)
        self._model = None
        self._tokenizer = None
        self._pipeline = None
        
        logger.info(f"LLM Generator initialized with {model_name}")

    def _load_model(self) -> None:
        """Load the model and tokenizer (lazy loading)."""
        if self._model is not None:
            return
            
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
        )
        
        # Set pad token if not set
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        
        # Load model with memory optimization
        model_kwargs = {
            "cache_dir": self.cache_dir,
            "torch_dtype": torch.float32 if self.device == "cpu" else torch.float16,
            "low_cpu_mem_usage": True,
        }
        
        # Add device mapping for GPU
        if self.device != "cpu":
            model_kwargs["device_map"] = self.device
        
        # Add 8-bit quantization if requested
        if self.load_in_8bit and self.device != "cpu":
            model_kwargs["load_in_8bit"] = True
            model_kwargs.pop("torch_dtype", None)
        
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs,
        )
        
        # Move to device if needed
        if self.device == "cpu":
            self._model = self._model.to("cpu")
        
        # Create pipeline for easier generation
        self._pipeline = pipeline(
            "text-generation",
            model=self._model,
            tokenizer=self._tokenizer,
            device=0 if self.device == "cuda" else -1,
        )
        
        logger.info("Model loaded successfully")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> GenerationResult:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            system_prompt: System prompt (optional)
            max_new_tokens: Override max new tokens
            temperature: Override temperature
            top_p: Override top_p
            
        Returns:
            GenerationResult object
        """
        import time
        
        # Load model if not loaded
        self._load_model()
        
        # Use defaults if not specified
        max_new_tokens = max_new_tokens or self.max_new_tokens
        temperature = temperature or self.temperature
        top_p = top_p or self.top_p
        
        # Format prompt for chat model
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        formatted_prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # Tokenize input
        inputs = self._tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
        )
        input_length = inputs["input_ids"].shape[1]
        
        # Generate
        start_time = time.time()
        
        with torch.inference_mode():
            outputs = self._pipeline(
                formatted_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        # Extract generated text
        generated_text = outputs[0]["generated_text"]
        
        # Remove the prompt from the output
        if generated_text.startswith(formatted_prompt):
            generated_text = generated_text[len(formatted_prompt):].strip()
        
        # Calculate token counts
        output_tokens = self._tokenizer.encode(generated_text, add_special_tokens=False)
        generated_tokens = len(output_tokens)
        
        return GenerationResult(
            text=generated_text,
            prompt_tokens=input_length,
            generated_tokens=generated_tokens,
            total_tokens=input_length + generated_tokens,
            latency_ms=latency_ms,
        )

    def generate_rag_response(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> GenerationResult:
        """
        Generate a RAG response given a question and context.
        
        Args:
            question: User question
            context: Retrieved context
            system_prompt: Custom system prompt (optional)
            
        Returns:
            GenerationResult object
        """
        # Use default system prompt if not provided
        system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        # Format the prompt
        prompt = self.DEFAULT_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )
        
        return self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
        )

    def unload_model(self) -> None:
        """Unload the model to free memory."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            del self._pipeline
            self._model = None
            self._tokenizer = None
            self._pipeline = None
            
            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Model unloaded")

    def get_model_info(self) -> dict:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        info = {
            "model_name": self.model_name,
            "device": self.device,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "loaded": self._model is not None,
        }
        
        if self._model is not None:
            # Get model size
            param_count = sum(p.numel() for p in self._model.parameters())
            info["parameters"] = f"{param_count / 1e9:.2f}B"
            
            # Get memory usage
            if self.device == "cuda":
                info["gpu_memory_allocated"] = f"{torch.cuda.memory_allocated() / 1e9:.2f} GB"
        
        return info


def main():
    """Test the LLM generator."""
    # Initialize generator
    generator = LLMGenerator(
        device="cpu",
        max_new_tokens=128,
    )
    
    print(f"Model info: {generator.get_model_info()}")
    
    # Test simple generation
    print("\n--- Testing simple generation ---")
    result = generator.generate(
        prompt="What is a transformer model?",
        max_new_tokens=50,
    )
    print(f"Generated: {result.text}")
    print(f"Tokens: {result.generated_tokens}, Latency: {result.latency_ms:.0f}ms")
    
    # Test RAG generation
    print("\n--- Testing RAG generation ---")
    context = """
    The pipeline() function is the easiest way to use a pretrained model for inference.
    It handles preprocessing, model inference, and postprocessing automatically.
    You can use pipelines for text classification, token classification, question answering, and more.
    """
    
    result = generator.generate_rag_response(
        question="What is the pipeline function used for?",
        context=context,
    )
    print(f"Question: What is the pipeline function used for?")
    print(f"Answer: {result.text}")
    print(f"Tokens: {result.generated_tokens}, Latency: {result.latency_ms:.0f}ms")


if __name__ == "__main__":
    main()
