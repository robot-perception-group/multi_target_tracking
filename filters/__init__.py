"""
Multi-Target Tracking (MTT) Filters package.

This package provides implementations of tracking filters like Kalman Filters
and their variants.
"""

# Import all filter implementations here
from .basic_filter import BasicFilter
from .KFTrack import KFTrack
from .KF3D_standalone import KF3D_standalone

# Define what should be available when importing from this package
__all__ = [
    'BasicFilter',
    'KFTrack',
    'KF3D_standalone',
]
