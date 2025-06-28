"""
Distributed Multi-Target Tracking (MTT) Trackers Package.

This package contains implementations of distributed trackers for multi-target tracking
applications. It includes algorithms for tracking multiple objects with multiple 
observers across 3D spaces in decentralized or synchronized settings.
"""

from .basic_distributed_tracker import BasicDistributedTracker
from .distributed_jpda import DistributedJPDA
from .synchronized_tracker import SynchronizedDistributedTracker

__all__ = [
    # basic_distributed_tracker
    'BasicDistributedTracker',

    # distributed_jpda
    'DistributedJPDA',

    # synchronized_tracker
    'SynchronizedDistributedTracker',
    ]
