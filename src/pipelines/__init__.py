"""Pipelines module for index building and evaluation."""

from src.pipelines.build_index import build_index
from src.pipelines.evaluate import evaluate_retrieval

__all__ = ["build_index", "evaluate_retrieval"]
