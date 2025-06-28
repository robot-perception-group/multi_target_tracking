# Standard library imports
from abc import ABC, abstractmethod
import os
from pathlib import Path
import logging
from typing import List, Optional, TYPE_CHECKING

# Third party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from ..parameterManager import ParameterManager

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement
    from ..track.track import Track

# Create logger
logger = logging.getLogger(__name__)

class BasicLikelihood(ABC):
    """Base class for all association algorithms in multi-target tracking.
    
    This class defines the interface that all associators must implement.
    """
    
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """Initialize the associator.
        
        Args:
            yaml_file: Path to configuration file (Optional)
        """
        if yaml_file is None:
            yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        self.params = ParameterManager(yaml_file)
        self.PD: float = self.params.get_param('PD') # Probability of Detection
        self.PG: float = self.params.get_param('PG') # Probability of Gating
    
    @abstractmethod
    def likelihood(self, track: "Track", measurement: "PosMeasurement") -> float:
        """Calculate the likelihood of a measurement belonging to a track.
        
        Args:
            track: The track to calculate likelihood for
            measurement: The measurement to calculate likelihood for
            
        Returns:
            Likelihood value representing the probability that the measurement belongs to the track
        """
        pass

    def likelihood_matrix(
            self, 
            tracks: List["Track"],
            measurements: NDArray[np.object_],
            clutter_column: bool,
            ) -> NDArray[np.float64]:
        """Compute the likelihood matrix for track-to-measurement association.
        
        Args:
            tracks: List of track objects to associate
            measurements: Array of measurement objects to associate
            clutter_column: If True, adds a column representing clutter/false alarms
                with values (1-PD*PG)
        
        Returns:
            NDArray[np.float64]: Matrix containing likelihood values for each track-measurement pair.
                Shape is (num_tracks, num_measurements) if clutter_column is False,
                or (num_tracks, num_measurements+1) if clutter_column is True.
        """
        likelihood_matrix = np.zeros((len(tracks), len(measurements)), dtype=float)
        for i, track in enumerate(tracks):
            for j, measurement in enumerate(measurements):
                likelihood_matrix[i, j] = self.likelihood(track, measurement)

        if clutter_column:
            # Add clutter column (first column) to the likelihood matrix
            clutter_column = np.ones((len(tracks), 1), dtype=float) * (1 - self.PD * self.PG)
            likelihood_matrix = np.hstack((clutter_column, likelihood_matrix))

        return likelihood_matrix
