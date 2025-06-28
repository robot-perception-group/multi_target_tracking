# standard library imports
import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

# third-party imports
import numpy as np

# local application imports
from .basic_tracker import BasicTracker
from ..filters.KFTrack import KFTrack
from ..gaters import MahalanobisGater
from ..track.track import Track, TrackStage

if TYPE_CHECKING:
    # Only used for type hints
    from ..filters.basic_filter import BasicFilter
    from ..gaters import BasicGater
    from ..measurement import PosMeasurement

logger = logging.getLogger(__name__)

class SingleTargetTracker(BasicTracker):
    """
    Single Target Tracker (STT) implementation.
    
    This tracker maintains at most one track at a time, using a Kalman filter
    for state estimation and Mahalanobis distance for measurement gating.
    """
    
    def __init__(
            self, 
            filter_obj: Optional["BasicFilter"] = None, 
            gater: Optional["BasicGater"] = None,
            ) -> None:
        """
        Initialize the Single Target Tracker.
        
        Args:
            filter_obj: Kalman filter instance for state estimation. Defaults to KFTrack.
            gater: Gater object for measurement validation. Defaults to MahalanobisGater.
        """        
        # Set defaults if None provided
        if filter_obj is None:
            filter_obj = KFTrack()
        if gater is None:
            gater = MahalanobisGater()
            
        # Since we're using a single target tracker, we don't need any association logic
        associator = None
        
        super().__init__(filter_obj, associator, gater)

    def evaluate(self, timestamp: float, measurement: "PosMeasurement") -> Dict[str, Any]:
        """
        Process new measurement and update tracker state.
        
        Args:
            measurement: New position measurement to process
            
        Returns:
            Dict containing:
                - tracks: List of current tracks
                - timestamp: Timestamp of the processed measurement
        """
        # check if a track was initialized
        if not self.tracks:
            logger.debug('No track initialized. Creating new track.')
            track_state = np.concatenate((measurement.position, np.zeros((3,1))))
            track_cov = np.bmat([
                [measurement.covariance, np.zeros((3, 3))],
                [np.zeros((3, 3)), np.eye(3)],
                ])
            self.tracks.append(
                Track(
                    timestamp, 
                    track_state,
                    track_cov,
                    TrackStage.CONFIRMED
                    )
                )
            return {
                'tracks': self.tracks,
                'timestamp': timestamp
            }

        # check for backward jumps in time
        if self.tracks[0].timestamp > timestamp:
            logger.warning(
                f'Backwards jump in time detected. '
                f'Ignoring measurement at {timestamp} '
                f'for track {self.tracks[0].id}'
            )
            return {
                'tracks': self.tracks,
                'timestamp': measurement.timestamp
            }
        
        # Perform prediction step
        state_est, cov_est = self.filter.predict(
            self.tracks[0].state,
            self.tracks[0].covariance,
            timestamp - self.tracks[0].timestamp
        )
        self.tracks[0].add_prediction(state_est, cov_est, timestamp)
        
        # check if measurement is within gate
        if not self.gater.gate(self.tracks[0], measurement):
            logger.debug(
                f'Measurement at {timestamp} is outside '
                f'the gate for track {self.tracks[0].id}'
            )
            return {
                'tracks': self.tracks,
                'timestamp': timestamp
            }
        
        # Perform update step
        state_upd, cov_upd = self.filter.update(state_est, cov_est, measurement)

        # Update track with new state
        self.tracks[0].update(timestamp, state_upd, cov_upd)

        # Return results
        return {
            'tracks': self.tracks,
            'timestamp': timestamp
        }
