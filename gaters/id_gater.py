"""
IDGater class
------------
This module contains the IDGater class, which is a gating algorithm based on 
confidence scores derived from zebra stripe patterns for identification.

The IDGater evaluates whether a confidence score is high enough to associate
an ID with a zebra. When the confidence score is above a specified threshold,
the measurement is considered valid for association. This is particularly useful
in stripe-based zebra identification systems where confidence in the ID match 
varies based on visibility, angle, and other conditions.
"""
# Standard library imports
from typing import Optional, TYPE_CHECKING

# Local application imports
from .basic_gater import BasicGater
from .mahalanobis_gater import MahalanobisGater

if TYPE_CHECKING:
    # Only used for type hints
    from ..track import Track
    from ..measurement import PosMeasurement

class IDGater(BasicGater):
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the ID gater with a threshold value loaded from configuration.
        
        Raises
        ------
        ValueError
            If threshold is not between 0 and 1.
        """
        super().__init__(yaml_file)
        threshold = self.params.get_param('thresholdID', 0.4)
        # Validate that threshold is between 0 and 1
        if threshold < 0 or threshold > 1:
            raise ValueError("Threshold must be between 0 and 1")
        self.threshold = threshold
        self.mahalanobis_gater = MahalanobisGater(yaml_file)

    def gate(self, track: "Track", measurement: "PosMeasurement") -> bool:
        """
        Check if the track ID matches the measurement ID.
        
        Parameters
        ----------
        track : Track
            The track being evaluated.
        measurement : PosMeasurement
            The measurement being evaluated for association.
            
        Returns
        -------
        bool
            True if the track's measurement ID matches the measurement's ID,
            False otherwise.
        """
        probability = measurement.id @ track.meas_id
        return (probability >= self.threshold) and self.mahalanobis_gater.gate(track, measurement)
