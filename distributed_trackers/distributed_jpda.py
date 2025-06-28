# Standard library imports
import logging
from typing import Optional, TYPE_CHECKING
import copy
import bisect  # Standard library module for binary search

# Third party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports - used at runtime
from .basic_distributed_tracker import BasicDistributedTracker
from ..trackers import JPDATracker

if TYPE_CHECKING:
    # Local application imports - only used for type hints
    from ..filters.basic_filter import BasicFilter
    from ..gaters.basic_gater import BasicGater
    from ..likelihoods.basic_likelihood import BasicLikelihood
    from ..track.track_scoring import TrackScoring

logger = logging.getLogger(__name__)


class DistributedJPDA(BasicDistributedTracker, JPDATracker):
    """Distributed tracker that can handle out-of-order measurements.
    
    This implementation maintains a history of tracker states and can roll back
    to reprocess when a late measurement arrives.
    """
    
    def __init__(
        self,
        history_limit: float = 2.0,  # How far back in time (seconds) we accept measurements
        max_history_size: int = 20,  # Maximum number of states to keep in history
        drone_id: int = 0,
        filter_obj: Optional["BasicFilter"] = None, 
        gater: Optional["BasicGater"] = None, 
        likelihood: Optional["BasicLikelihood"] = None, 
        track_logic: Optional["TrackScoring"] = None,
        **kwargs
    ):
        """Initialize the Distributed JPDA Tracker.
        
        Args:
            history_limit: Maximum age of measurements to accept (seconds)
            max_history_size: Maximum number of historical states to keep
            drone_id: ID of the drone this tracker belongs to
            filter_obj: Filter instance for state estimation
            gater: Gater object for measurement validation
            likelihood: Component for calculating likelihoods between measurements and tracks 
            track_logic: Track management logic
            **kwargs: Additional tracker parameters
        """
        # Initialize the base classes
        BasicDistributedTracker.__init__(self)
        JPDATracker.__init__(self, filter_obj, gater, likelihood, track_logic, drone_id, **kwargs)
        
        self.history_limit = history_limit
        self.max_history_size = max_history_size
        self.latest_processed_time = 0.0
        
        # Track history: list of (timestamp, tracks, measurements, drone_id) tuples
        self.track_history = []
        self.track_history.append((0.0, self.tracks, [], self.drone_id))  # Initial state
        
    def add_measurements(
            self, 
            timestamp: float, 
            measurements: NDArray[np.object_], 
            drone_id: int,
            ) -> None:
        """Add measurements to the buffer and determine whether reprocessing is needed.
        
        Args:
            timestamp: Time when measurements were taken
            measurements: Array of position measurements
            drone_id: ID of the drone providing the measurements
        """
        if not measurements.any():
            return
            
        # Add measurements to buffer - find insertion point first
        if self.latest_processed_time - self.history_limit < timestamp and self.track_history[0][0] < timestamp:
            entry = (timestamp, [], measurements, drone_id)
            # Python 3.8 compatible binary search
            timestamps = [x[0] for x in self.track_history]
            insertion_idx = bisect.bisect_right(timestamps, timestamp)
            self.track_history.insert(insertion_idx, entry)
            # Now we know exactly where it was inserted
            self._reprocess_from_history(insertion_idx)

        while len(self.track_history) > self.max_history_size:
            self.track_history.pop(0)  # Remove oldest entry
            
    def _reprocess_from_history(self, index: int) -> None:
        """Roll back to a historical state and reprocess measurements from that point.
        
        Args:
            start_time: Timestamp to roll back to
        """
        # roll back to the index
        self.tracks = copy.deepcopy(self.track_history[index-1][1])

        for i in range(index, len(self.track_history)):
            timestamp, _, measurements, drone_id = self.track_history[i]
            self.evaluate((timestamp, measurements, drone_id))
            self.track_history[i] = (timestamp, copy.deepcopy(self.tracks), measurements, drone_id)