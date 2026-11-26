"""Human vs. AI source-code detector: data loading, model, training and explanations."""

from .pipeline import build_pipeline
from .explain import explain

__all__ = ["build_pipeline", "explain"]
