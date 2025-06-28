"""
Multi-Target Tracking (MTT) Gaters package.

This package provides different gating implementations for filtering
measurements in tracking algorithms.
"""

from .basic_gater import BasicGater
from .id_gater import IDGater
from .mahalanobis_gater import MahalanobisGater, SimpleMahalanobisGater

__all__ = [
    'BasicGater', 
    'IDGater', 
    'MahalanobisGater', 
    'SimpleMahalanobisGater',
    ]
