"""
This module contains the abstract base class for measurement gating algorithms.
"""

# Standard library imports
from abc import ABC, abstractmethod
import os
from pathlib import Path
from typing import List, Optional, TYPE_CHECKING

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from ..parameterManager import ParameterManager

if TYPE_CHECKING:
    # Local application imports - only used for type hints
    from ..track import Track
    from ..measurement import PosMeasurement

class BasicGater(ABC):
    """
    Abstract base class for measurement gating algorithms.
    """ 
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the gater with a configuration file.

        Args:
            yaml_file: Path to configuration file (Optional)
        """
        if yaml_file is None:
            yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        self.params = ParameterManager(yaml_file)
    
    @abstractmethod
    def gate(self, track: "Track", measurement: "PosMeasurement") -> bool:
        """
        Gate a measurement against a track's predicted state.
        
        Parameters:
            track: The track containing predicted state and covariance
            measurement: The measurement to be validated
            
        Returns:
            bool: True if measurement passes the gate, False otherwise
        """
        pass

    def validation_matrix(
        self, 
        tracks: List["Track"], 
        measurements: NDArray[np.object_]
        ) -> NDArray[np.bool_]:
        """
        Create a validation matrix for gating.
                
        Parameters:
            tracks: List of tracks to validate against
            measurements: List of measurements to validate
            
        Returns:
            NDArray[np.bool_]: Boolean validation matrix of shape (num_tracks, num_measurements)
                        where validation_matrix[i,j] is True if measurement j passes
                        the gate for track i.
        """
        num_tracks = len(tracks)
        num_measurements = len(measurements)
        validation_matrix = np.zeros((num_tracks, num_measurements), dtype=bool)
        
        for i, track in enumerate(tracks):
            for j, meas in enumerate(measurements):
                validation_matrix[i, j] = self.gate(track, meas)
        
        return validation_matrix