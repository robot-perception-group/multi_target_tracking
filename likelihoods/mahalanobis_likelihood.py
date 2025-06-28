# Standard library imports
import logging
from typing import List, Optional, TYPE_CHECKING

# Third-party imports
import numpy as np
from numpy.typing import NDArray
import scipy.stats as stats

# Local application imports
from .basic_likelihood import BasicLikelihood

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement
    from ..track.track import Track

logger = logging.getLogger(__name__)

class MahalanobisLikelihood(BasicLikelihood):
    """Likelihood calculator using Mahalanobis distance for association.
    
    Calculates likelihood based on the Mahalanobis distance between the track's
    predicted state and the measurement, considering the track's covariance.
    """

    def likelihood(self, track: "Track", measurement: "PosMeasurement") -> float:
        """Calculate the likelihood of a measurement belonging to a track using Mahalanobis distance.
        
        Computes the Mahalanobis distance between the measurement position and the track's
        predicted state, then converts this to a likelihood using the chi-squared CDF.
        
        Args:
            track: The track to calculate likelihood for
            measurement: The measurement to calculate likelihood for
            
        Returns:
            float: Likelihood value representing the probability that the measurement belongs to the track
        """
        diff = measurement.position - track.predicted_state[:3]
        inv_cov = np.linalg.inv(track.predicted_covariance[:3, :3])
        mahalanobis_distance = diff.T @ inv_cov @ diff
        likelihood = 1-stats.chi2.cdf(mahalanobis_distance, df=3)

        return likelihood

    def likelihood_matrix(
            self, 
            tracks: List["Track"],
            measurements: NDArray[np.object_],
            clutter_column: Optional[bool] = False,
            ) -> NDArray[np.float64]:
        """Compute the likelihood matrix for Mahalanobis distance-based association.
        
        Calculates the basic likelihood matrix using the Mahalanobis distance method.
        
        Args:
            tracks: List of track objects to associate
            measurements: Array of measurement objects to associate
            clutter_column: If True, adds a column representing clutter/false alarms
            
        Returns:
            NDArray[np.float64]: Matrix containing likelihood values for each track-measurement pair
        """
        likelihood_matrix = super().likelihood_matrix(tracks, measurements, clutter_column)

        # Not needed since EHM2 should already normalize
        # Normalize each row with probabilities 
        # for row_idx, row in enumerate(likelihood_matrix):
        #     total = np.sum(row)
        #     if total > 0:
        #         likelihood_matrix[row_idx, :] /= total
        #     else:
        #         likelihood_matrix[row_idx, :] = np.zeros_like(row) 
        return likelihood_matrix
