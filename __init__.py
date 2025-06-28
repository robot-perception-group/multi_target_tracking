"""
Multi-Target Tracking (MTT) package.
Provides implementations of various tracking algorithms and supporting components.
"""

# Import essential classes for direct access
from .measurement import PosMeasurement, PosVelMeasurement

# Import from subpackages (for namespace access)
from . import gaters
from . import likelihoods
from . import filters
from . import track
from . import trackers
from . import distributed_trackers

# Import all classes from subpackages to top level
from .gaters import *
from .likelihoods import *
from .filters import *
from .track import *
from .trackers import *
from .distributed_trackers import *

# Version information
__version__ = "0.1.0"

# Combine all exports from subpackages and add local ones
__all__ = [
    # Classes from measurement module
    "PosMeasurement",
    "PosVelMeasurement",
]

# Extend __all__ with items from subpackages
__all__.extend(gaters.__all__)
__all__.extend(likelihoods.__all__)
__all__.extend(filters.__all__)
__all__.extend(track.__all__)
__all__.extend(trackers.__all__)
__all__.extend(distributed_trackers.__all__)
