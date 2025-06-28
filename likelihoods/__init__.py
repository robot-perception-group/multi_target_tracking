"""
Multi-Target Tracking (MTT) Likelihoods module.

This package provides different likelihood calculation algorithms for computing
the association probabilities between measurements and tracks in multi-target
tracking systems.
"""

from .basic_likelihood import BasicLikelihood
from .id_likelihood import IdLikelihood
from .mahalanobis_likelihood import MahalanobisLikelihood

__all__ = [
    'BasicLikelihood',
    'IdLikelihood',
    'MahalanobisLikelihood'
]
