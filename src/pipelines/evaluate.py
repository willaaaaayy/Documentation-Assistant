"""
Evaluation metrics for RAG system.
Measures retrieval quality and answer relevance.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from tqdm import tqdm


@dataclass
class EvaluationResult:
    """Result of evaluation."""

    metric_name: str
    value: float
    details: dict


@dataclass
class TestQuestion:
    """Test question with expected answers."""

    question: str
    relevant_doc_ids: list[str]
    expected_answer_keywords: Optional[list[str]] = None


def calculate_hit_rate(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """
    Calculate Hit Rate @ k.
    
    Measures if any relevant document is in top-k results.
    
    Args:
        retrieved_ids: List of retrieved document IDs
        relevant_ids: List of relevant document IDs
        k: Number of top results to consider
        
    Returns:
        Hit rate (0 or 1)
    """
    top_k = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0


def calculate_mrr(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """
    Calculate Mean Reciprocal Rank.
    
    Measures the rank of the first relevant document.
    
    Args:
        retrieved_ids: List of retrieved document IDs
        relevant_ids: List of relevant document IDs
        
    Returns:
        Reciprocal rank (0 to 1)
    """
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def calculate_recall(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """
    Calculate Recall @ k.
    
    Measures what fraction of relevant documents are retrieved.
    
    Args:
        retrieved_ids: List of retrieved document IDs
        relevant_ids: List of relevant document IDs
        k: Number of top results to consider
        
    Returns:
        Recall score (0 to 1)
    """
    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for doc_id in relevant_ids if doc_id in top_k)
    return relevant_retrieved / len(relevant_ids) if relevant_ids else 0.0


def calculate_ndcg(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain @ k.
    
    Measures ranking quality considering position.
    
    Args:
        retrieved_ids: List of retrieved document IDs
        relevant_ids: List of relevant document IDs
        k: Number of top results to consider
        
    Returns:
        NDCG score (0 to 1)
    """
    # DCG
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            dcg += 1.0 / np.log2(i + 2)  # i + 2 because log2(1) = 0
    
    # Ideal DCG
    ideal_dcg = 0.0
    for i in range(min(len(relevant_ids), k)):
        ideal_dcg += 1.0 / np.log2(i + 2)
    
    return dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def evaluate_retrieval(
    test_questions: list[TestQuestion],
    retriever,
    k_values: list[int] = [1, 3, 5, 10],
) -> dict[str, float]:
    """
    Evaluate retrieval quality on test questions.
    
    Args:
        test_questions: List of test questions
        retriever: Retriever instance
        k_values: Values of k to evaluate
        
    Returns:
        Dictionary of metric names to values
    """
    results = {
        "num_questions": len(test_questions),
    }
    
    # Initialize metric accumulators
    hit_rates = {k: [] for k in k_values}
    mrr_scores = []
    recall_scores = {k: [] for k in k_values}
    ndcg_scores = {k: [] for k in k_values}
    
    for test_q in tqdm(test_questions, desc="Evaluating"):
        # Retrieve documents
        docs = retriever.retrieve(test_q.question, top_k=max(k_values))
        retrieved_ids = [doc.chunk_id for doc in docs]
        
        # Calculate metrics
        for k in k_values:
            hit_rates[k].append(
                calculate_hit_rate(retrieved_ids, test_q.relevant_doc_ids, k)
            )
            recall_scores[k].append(
                calculate_recall(retrieved_ids, test_q.relevant_doc_ids, k)
            )
            ndcg_scores[k].append(
                calculate_ndcg(retrieved_ids, test_q.relevant_doc_ids, k)
            )
        
        mrr_scores.append(
            calculate_mrr(retrieved_ids, test_q.relevant_doc_ids)
        )
    
    # Aggregate results
    for k in k_values:
        results[f"hit_rate@{k}"] = np.mean(hit_rates[k])
        results[f"recall@{k}"] = np.mean(recall_scores[k])
        results[f"ndcg@{k}"] = np.mean(ndcg_scores[k])
    
    results["mrr"] = np.mean(mrr_scores)
    
    return results


def evaluate_answer_relevance(
    test_questions: list[TestQuestion],
    retriever,
    llm_generator,
) -> dict[str, float]:
    """
    Evaluate answer relevance.
    
    Checks if generated answers contain expected keywords.
    
    Args:
        test_questions: List of test questions
        retriever: Retriever instance
        llm_generator: LLM generator instance
        
    Returns:
        Dictionary of metric values
    """
    keyword_matches = []
    latencies = []
    
    for test_q in tqdm(test_questions, desc="Evaluating answers"):
        if not test_q.expected_answer_keywords:
            continue
        
        # Get context and generate answer
        context, _ = retriever.get_context(test_q.question)
        result = llm_generator.generate_rag_response(test_q.question, context)
        
        # Check keyword presence
        answer_lower = result.text.lower()
        matches = sum(
            1 for keyword in test_q.expected_answer_keywords
            if keyword.lower() in answer_lower
        )
        keyword_matches.append(matches / len(test_q.expected_answer_keywords))
        latencies.append(result.latency_ms)
    
    return {
        "keyword_match_rate": np.mean(keyword_matches) if keyword_matches else 0.0,
        "avg_latency_ms": np.mean(latencies) if latencies else 0.0,
    }


def load_test_questions(path: str | Path) -> list[TestQuestion]:
    """
    Load test questions from JSON file.
    
    Args:
        path: Path to test questions file
        
    Returns:
        List of TestQuestion objects
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return [
        TestQuestion(
            question=item["question"],
            relevant_doc_ids=item.get("relevant_doc_ids", []),
            expected_answer_keywords=item.get("expected_keywords"),
        )
        for item in data
    ]


def create_sample_test_questions() -> list[TestQuestion]:
    """Create sample test questions for evaluation."""
    return [
        TestQuestion(
            question="How do I use pipeline for text classification?",
            relevant_doc_ids=["pipeline", "text_classification"],
            expected_answer_keywords=["pipeline", "classification", "sentiment"],
        ),
        TestQuestion(
            question="What is the difference between AutoModel and BertModel?",
            relevant_doc_ids=["automodel", "bertmodel", "model"],
            expected_answer_keywords=["AutoModel", "BertModel", "architecture"],
        ),
        TestQuestion(
            question="How can I fine-tune a transformer model?",
            relevant_doc_ids=["fine-tuning", "training", "trainer"],
            expected_answer_keywords=["fine-tune", "Trainer", "training"],
        ),
        TestQuestion(
            question="What is tokenization?",
            relevant_doc_ids=["tokenization", "tokenizer"],
            expected_answer_keywords=["tokenizer", "tokens", "encode"],
        ),
        TestQuestion(
            question="How do I save and load a model?",
            relevant_doc_ids=["save", "load", "serialization"],
            expected_answer_keywords=["save", "load", "from_pretrained"],
        ),
    ]


def main():
    """Run evaluation."""
    from src.models.embeddings import EmbeddingModel
    from src.retrieval.retriever import Retriever
    
    # Initialize components
    logger.info("Initializing components...")
    
    embedding_model = EmbeddingModel(device="cpu")
    retriever = Retriever(
        embedding_model=embedding_model,
        top_k=10,
    )
    
    # Load index
    index_path = Path("data/index")
    if not (index_path / "index.faiss").exists():
        logger.error("Index not found. Run build_index.py first.")
        return
    
    retriever.load_index(index_path)
    
    # Create test questions
    test_questions = create_sample_test_questions()
    
    # Evaluate retrieval
    logger.info("Evaluating retrieval...")
    results = evaluate_retrieval(test_questions, retriever)
    
    print("\n=== Retrieval Evaluation Results ===")
    for metric, value in results.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")


if __name__ == "__main__":
    main()
