"""Score each fitted model before averaging seeds, never an implicit ensemble."""
from .evaluate import score, METRICS

__all__ = ['score', 'METRICS']
