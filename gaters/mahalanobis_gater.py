"""
MahalanobisGater class
----------------------
This module contains the MahalanobisGater class, which is a gating 
algorithm based on the Mahalanobis distance between a measurement and a 
predicted state.

The Mahalanobis distance accounts for the correlation between variables and is scale-invariant.
It represents the distance between a point and a distribution, making it suitable for 
multivariate outlier detection in tracking systems. When the Mahalanobis distance is below
a specified threshold, the measurement is considered valid for association.
"""
# Standard library imports
from typing import Optional, TYPE_CHECKING

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from .basic_gater import BasicGater

if TYPE_CHECKING:
    # Only used for type hints
    from ..track import Track
    from ..measurement import PosMeasurement

class MahalanobisGater(BasicGater):
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the Mahalanobis gater with a threshold value loaded from configuration.
        
        Raises
        ------
        ValueError
            If threshold is negative.
        """
        super().__init__(yaml_file)
        threshold = self.params.get_param('thresholdMahalanobis', 3.0)
        # Validate that threshold is non-negative
        if threshold < 0:
            raise ValueError("Threshold must be non-negative")
        self.threshold = threshold

    def gate(self, track: "Track", measurement: "PosMeasurement") -> bool:
        """
        Determine if a measurement falls within the validation gate of a track using Mahalanobis distance.
        
        The Mahalanobis distance measures how many standard deviations away a measurement
        is from the track's predicted position, accounting for the uncertainty represented
        by the covariance matrix. This method computes this distance and compares it to the
        configured threshold.
        
        Parameters
        ----------
        track : Track
            The track containing the predicted state and covariance matrix
        measurement : PosMeasurement
            The measurement to be validated against the track
            
        Returns
        -------
        bool
            True if the Mahalanobis distance is less than or equal to the threshold,
            indicating the measurement is a valid candidate for association with the track.
            False if the distance exceeds the threshold or if the covariance matrix is singular.
            
        Notes
        -----
        The calculation extracts the position components (first 3 elements) from the 
        track's state vector and covariance matrix. It then computes:
        mahalanobis_distance = sqrt((measurement - predicted_position)ᵀ · inv(covariance) · (measurement - predicted_position))
        """
        diff = measurement.position - track.predicted_state[:3]
        try:
            inv_cov = np.linalg.inv(track.predicted_covariance[:3, :3])
        except np.linalg.LinAlgError:
            # Singular covariance, reject measurement
            return False
        mahalanobis_distance = np.sqrt(float(diff.T @ inv_cov @ diff))
        return mahalanobis_distance <= self.threshold

class SimpleMahalanobisGater(BasicGater):
    def __init__(self, threshold: float = 3.0):
        """
        Initialize the Mahalanobis gater with a threshold value.
        
        Parameters
        ----------
        threshold : float, default=3.0
            Threshold value for gating in terms of standard deviations.
            Measurements with Mahalanobis distance less than this threshold are
            accepted.
        
        Raises
        ------
        ValueError
            If threshold is negative.
        """
        # Validate that threshold is non-negative
        if threshold < 0:
            raise ValueError("Threshold must be non-negative")
        self.threshold = threshold

    def gate(
            self, 
            state: NDArray[np.float64], 
            cov: NDArray[np.float64], 
            measurement: NDArray[np.float64]
        ) -> bool:
        """
        Determine if a measurement falls within the validation gate of a track using Mahalanobis distance.
                
        Parameters
        ----------
        state : StateVector
            The state vector to compare against
        cov : CovarianceMatrix
            The covariance matrix of the state
        measurement : NDArray[np.float64]
            The measurement vector to be validated
            
        Returns
        -------
        bool
            True if the Mahalanobis distance is less than or equal to the threshold
        """
        diff = measurement - state
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # Singular covariance, reject measurement
            return False
        mahalanobis_distance = np.sqrt(float(diff.T @ inv_cov @ diff))
        return mahalanobis_distance <= self.threshold
