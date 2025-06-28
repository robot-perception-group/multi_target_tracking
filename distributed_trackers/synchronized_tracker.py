# Standard library imports
import logging
from typing import List, Tuple, TYPE_CHECKING
import bisect  # Standard library module for binary search

# Third party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from .basic_distributed_tracker import BasicDistributedTracker
from ..trackers.basic_tracker import BasicTracker
from ..track import Track

logger = logging.getLogger(__name__)


class SynchronizedDistributedTracker(BasicDistributedTracker):
    """Distributed tracker that synchronizes measurements from multiple drones.
    
    This implementation waits for measurements from all drones before processing,
    with a configurable timeout to prevent blocking if a drone stops reporting.
    """
    
    def __init__(
        self,
        tracker: BasicTracker,
        num_drones: int,
        wait_limit: float = 0.5,  # Max wait time in seconds
        buffer_size: int = 20,    # Maximum number of measurement sets to buffer
    ):
        """Initialize the Synchronized Distributed Tracker.
        
        Args:
            tracker: The basic tracker instance to use for processing measurements
            num_drones: Number of drones participating in the distributed tracking
            wait_limit: Maximum time to wait for measurements from all drones (seconds)
            buffer_size: Maximum number of measurement sets to keep in buffer
        """
        self.tracker: BasicTracker = tracker
        self.num_drones: int = num_drones
        self.wait_limit: float = wait_limit
        self.buffer_size: int = buffer_size
        
        # Use a list instead of SortedList, with manual management
        self._buffer: List[Tuple[float, NDArray[np.object_], int]] = []  # Will store (timestamp, measurements, drone_id) tuples
        self.latest_drone_timestamps: NDArray = np.full(num_drones, np.nan)
        
        # Keep track of the latest timestamp we've processed
        self.last_processed_time = 0.0
        
    # TODO: find out what ids are used for the drones
    def add_measurements(
        self,
        timestamp: float, 
        measurements: NDArray[np.object_], 
        drone_id: int,
        ) -> None:
        """Add measurements from a drone to the buffer.
        
        Args:
            timestamp: Time when measurements were taken
            measurements: Array of position measurements from a drone
            drone_id: ID of the drone that provided the measurements
        """
        if not measurements.any():
            return
        
        # Find the correct position and insert (Python 3.8 compatible)
        entry = (timestamp, measurements, drone_id)
        timestamps = [x[0] for x in self._buffer]
        insertion_idx = bisect.bisect_right(timestamps, timestamp)
        self._buffer.insert(insertion_idx, entry)
        
        self.latest_drone_timestamps[drone_id-1] = timestamp
        logger.debug(f"Drone {drone_id} added measurements at {timestamp}.")

        # process if all drones have reported or if the wait limit is exceeded
        if not np.isnan(self.latest_drone_timestamps).any():
            logger.debug("All drones have reported. Processing buffer.")
            self._process_buffer()
        elif timestamp - self.last_processed_time > self.wait_limit:
            logger.info(
                f"Wait limit exceeded. Processing data without all drones. "
            )
            self._process_buffer()

        # Maintain buffer size limit
        while len(self._buffer) > self.buffer_size:
            self._buffer.pop(0)  # Remove oldest entry
            logger.warning("Buffer size exceeded. Oldest entry removed. " \
            "Increase buffer size or decrease wait limit.")
        return
    
    def _process_buffer(self) -> BasicTracker:
        """Process measurements in the buffer up to the minimum timestamp among all reporting drones.
        
        Returns:
            BasicTracker: The updated tracker instance
        """
        if not self._buffer:
            return self.tracker
            
        # if self.latest_drone_timestamps has only nans, we have no measurements to process
        if np.isnan(self.latest_drone_timestamps).all():
            logger.warning("No measurements to process.")
            return self.tracker
        
        self.last_processed_time = np.nanmin(self.latest_drone_timestamps)

        while self._buffer and self._buffer[0][0] <= self.last_processed_time:
            self.tracker.evaluate(self._buffer.pop(0))

        # Reset newest time for drones that have been processed
        processed_indices = np.where(self.latest_drone_timestamps <= self.last_processed_time)[0]
        self.latest_drone_timestamps[processed_indices] = np.nan
                
        return self.tracker
    
    @property
    def tracks(self) -> List[Track]:
        """Get the current tracks from the tracker.
        
        Returns:
            List[NDArray[np.object_]]: List of current tracks
        """
        return self.tracker.tracks