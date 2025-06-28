# Standard library imports
import logging
from typing import List, Optional, TYPE_CHECKING

# Third party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from .basic_likelihood import BasicLikelihood

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement
    from ..track.track import Track

# Create logger
logger = logging.getLogger(__name__)

class IdLikelihood(BasicLikelihood):
    """Likelihood calculator that matches tracks and measurements by ID.
    
    Uses the ID information stored in both tracks and measurements to calculate
    the association likelihood between them based on matching IDs.
    """

    def likelihood(self, track: "Track", measurement: "PosMeasurement") -> float:
        """Calculate the likelihood of a measurement belonging to a track based on ID.
        
        Computes the dot product between the track's measurement ID vector and
        the measurement's ID vector, resulting in a likelihood score.
        
        Args:
            track: The track to calculate likelihood for
            measurement: The measurement to calculate likelihood for
            
        Returns:
            float: Likelihood value representing the probability that the measurement belongs to the track
        """
        #  linear model for association probability
        return track.meas_id @ measurement.id

    def likelihood_matrix(
        self, 
        tracks: List["Track"],
        measurements: NDArray[np.object_],
        clutter_column: Optional[bool] = False,
        ) -> NDArray[np.float64]:
        """Compute the likelihood matrix for ID association.
    
        Calculates the basic likelihood matrix and then normalizes it to create
        a probability distribution across each row (track).
    
        Args:
            tracks: List of track objects to associate
            measurements: Array of measurement objects to associate
            clutter_column: If True, adds a column representing clutter/false alarms
        
        Returns:
            NDArray[np.float64]: Normalized matrix containing likelihood values for each track-measurement pair
        """
        likelihood_matrix = super().likelihood_matrix(tracks, measurements, \
                                                      clutter_column)
        
        # Not needed since EHM2 should already normalize
        # Normalize each row with probabilities
        for row_idx, row in enumerate(likelihood_matrix):
            total = np.sum(row)
            if total > 0:
                likelihood_matrix[row_idx, :] /= total
            else:
                likelihood_matrix[row_idx, :] = np.zeros_like(row) 
        
        return likelihood_matrix
