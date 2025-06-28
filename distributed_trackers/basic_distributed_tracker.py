# Standard library imports
from abc import ABC, abstractmethod

# Third-party imports
import numpy as np
from numpy.typing import NDArray

class BasicDistributedTracker(ABC):
    """
    Abstract base class for distributed tracking systems.
    
    This class defines the basic structure of a distributed tracker that uses a 
    MTT tracker with data from multiple MAVs. It should provide methods for 
    adding measurements and processing them with a MTT algorithm.
    """
    
    def __init__(self):
        """
        Initialize the distributed tracker with its core components.
        """
        pass

    @abstractmethod
    def add_measurements(
        self, 
        timestamp: float, 
        measurements: NDArray[np.object_], 
        drone_id: int
    ) -> None:
        """
        Add measurements from a specific drone to the tracker.
        
        Args:
            timestamp: The time at which the measurements were taken.
            measurements: The measurements from the drone.
            drone_id: The ID of the drone providing the measurements.
        """
        pass