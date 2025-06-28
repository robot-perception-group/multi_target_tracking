"""
Track representation module for multi-target tracking systems.

This module provides the Track class which represents a single tracked object
within a multi-target tracking system. Each track maintains a history of state 
estimates, covariances, and timestamps with configurable maximum length, as well 
as predicted states for data association. The module also defines track lifecycle 
stages from tentative to deletion.
"""
# Standard library imports
from collections import deque
from enum import Enum, auto
import os
from pathlib import Path
from typing import List, Optional

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from ..parameterManager import ParameterManager

TRACK_ID = 0

# TODO: check if track state is needed (it might be more efficient to just use lists of tracks for each state)
class TrackStage(Enum):
    """
    Enum defining the possible lifecycle stages of a track.
    
    Stages:
        TENTATIVE: Track is newly created and not yet confirmed by multiple detections
        CONFIRMED: Track is confirmed and actively tracked with high confidence
        DELETED: Track is marked for deletion due to missed detections or other criteria
        ARCHIVED: Track is no longer active but kept for historical reference and analysis
    """
    TENTATIVE = auto()  # Track is newly created and not yet confirmed
    CONFIRMED = auto()  # Track is confirmed and actively tracked
    DELETED = auto()    # Track is marked for deletion
    ARCHIVED = auto()   # Tracks that are no longer active but kept for historical reference


class Track:
    """
    Base class representing a track with state information.

    A track represents a single object being tracked over time. It maintains
    a history of state estimates, corresponding covariances, and timestamps
    using deques with configurable maximum length. Each track has a unique 
    identifier and exists in one of several possible lifecycle stages 
    (tentative, confirmed, deleted, or archived).
    
    The track can also store predicted states used for data association and
    gating in the tracking algorithm.

    Attributes:
        id (int): Unique identifier for the track (auto-generated)
        stage (TrackStage): Current lifecycle stage of the track
        meas_id (Optional[int]): Associated measurement ID (if applicable)
        score (float): Track score or quality metric
        predicted_state (Optional[NDArray[np.float64]]): Predicted state for the next time step
        predicted_covariance (Optional[NDArray[np.float64]]): Predicted covariance for the next time step
        predicted_time (Optional[float]): Timestamp of the prediction
        maxlen (Optional[int]): Maximum length of history deques (None for unlimited)
        
    Private Attributes:
        _timestamp (deque): Deque containing timestamp history
        _state (deque): Deque containing state estimate history
        _covariance (deque): Deque containing covariance matrix history
        _measurements (deque): Deque for storing associated measurements
    """
    
    def __init__(
        self,
        timestamp: Optional[float] = None,
        state: Optional[NDArray[np.float64]] = None,
        covariance: Optional[NDArray[np.float64]] = None,
        stage: TrackStage = TrackStage.TENTATIVE,
        meas_id: Optional[int] = None, 
        yaml_file: Optional[str] = None
    ):
        """
        Initialize a new track.

        Args:
            timestamp (Optional[float]): Time of track creation/update. Defaults to None.
            state (Optional[NDArray[np.float64]]): Initial state estimate 
                (e.g., [x, y, z, vx, vy, vz] for 3D). Defaults to None.
            covariance (Optional[NDArray[np.float64]]): Initial state covariance matrix. 
                Defaults to None.
            stage (TrackStage): Initial track lifecycle stage. Defaults to TENTATIVE.
            meas_id (Optional[int]): ID of associated measurement that created this track. 
                Defaults to None.
            yaml_file (Optional[str]): Path to YAML configuration file. If None, uses 
                default config path. Defaults to None.
                
        Raises:
            ValueError: If maximum track length parameter is invalid.
        """
        global TRACK_ID
        self.id = TRACK_ID
        TRACK_ID += 1

        if yaml_file is None:
            yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        params = ParameterManager(yaml_file)

        maxlen = params.get_param('maximumTrackLength')
        self.maxlen = params.get_param('maximumTrackLength')
        if isinstance(self.maxlen, str) and self.maxlen.lower() in ['none', 'null', 'unlimited']:
            self.maxlen = None
        elif isinstance(self.maxlen, int) and self.maxlen >= 0:
            self.maxlen = maxlen
        else:
            raise ValueError(f"Invalid maximum track length: {self.maxlen}")

        self._timestamp = deque([timestamp] if timestamp is not None else [], maxlen=self.maxlen)
        self._state = deque([state] if state is not None else [], maxlen=self.maxlen)
        self._covariance = deque([covariance] if covariance is not None else [], maxlen=self.maxlen)
        self._measurements = deque(maxlen=self.maxlen) # Store measurements with highest fit for analysis of what measurements created this track
        self.stage = stage
        self.meas_id = meas_id
        self.score = 0.0

        # predicted state and covariance
        self.predicted_state = state
        self.predicted_covariance = covariance
        self.predicted_time = timestamp

    def update(
        self,
        timestamp: float,
        state: NDArray[np.float64],
        covariance: NDArray[np.float64]
    ) -> None:
        """
        Update the track with new state information.

        Adds a new state estimate, covariance, and timestamp to the track's
        history deques. Also updates the predicted state and covariance to match
        the latest values. If maximum length is reached, oldest entries are
        automatically removed.

        Args:
            timestamp (float): Time of the update
            state (NDArray[np.float64]): New state estimate
            covariance (NDArray[np.float64]): New state covariance matrix
        """
        self._timestamp.append(timestamp)
        self._state.append(state)
        self._covariance.append(covariance)
        self.predicted_state = state
        self.predicted_covariance = covariance

    def add_prediction(
        self,
        state: NDArray[np.float64],
        covariance: NDArray[np.float64],
        timestamp: float
    ) -> None:
        """
        Add prediction to the track without updating the state history.

        Stores a predicted state and covariance for a future time step,
        used for measurement gating and data association in the tracking
        algorithm. This does not affect the track's state history.

        Args:
            state (NDArray[np.float64]): Predicted state estimate for a future time step
            covariance (NDArray[np.float64]): Predicted state covariance matrix
            timestamp (float): Time of the prediction
        """
        self.predicted_state = state
        self.predicted_covariance = covariance
        self.predicted_time = timestamp

    @property
    def state(self) -> Optional[NDArray[np.float64]]:
        """
        Get the current state estimate of the track.

        Returns:
            Optional[NDArray[np.float64]]: The most recent state vector, 
                or None if the track has no states
        """
        if not self._state:
            return None
        return self._state[-1]

    @property
    def timestamp(self) -> Optional[float]:
        """
        Get the current timestamp of the track.

        Returns:
            Optional[float]: The most recent timestamp, or None if the track has no timestamps
        """
        if not self._timestamp:
            return None
        return self._timestamp[-1]

    @property
    def covariance(self) -> Optional[NDArray[np.float64]]:
        """
        Get the current covariance of the track.

        Returns:
            Optional[NDArray[np.float64]]: The most recent covariance matrix, 
                or None if the track has no covariances
        """
        if not self._covariance:
            return None
        return self._covariance[-1]

    def reset(self) -> None:
        """
        Reset the track to its initial state.

        Clears all history deques and predictions, returning the track to TENTATIVE stage.
        The track ID is preserved. This is useful when a track needs to be reused 
        instead of creating a new one.
        """
        self._timestamp.clear()
        self._state.clear()
        self._covariance.clear()
        self.predicted_state = None
        self.predicted_covariance = None
        self.stage = TrackStage.TENTATIVE

    @property
    def state_history(self) -> List[NDArray[np.float64]]:
        """
        Get the history of state estimates for the track.

        Returns:
            List[NDArray[np.float64]]: List of state vectors representing the complete 
                state history (up to maxlen entries)
        """
        return self._state

    @property
    def timestamp_history(self) -> List[float]:
        """
        Get the history of timestamps for the track.

        Returns:
            List[float]: List of timestamps corresponding to each state estimate 
                (up to maxlen entries)
        """
        return self._timestamp

    @property
    def covariance_history(self) -> List[NDArray[np.float64]]:
        """
        Get the history of covariances for the track.

        Returns:
            List[NDArray[np.float64]]: List of covariance matrices corresponding to 
                each state estimate (up to maxlen entries)
        """
        return self._covariance

    def getTrackHistory(self):
        """
        Get the complete history of the track.

        Returns:
            tuple: A tuple containing:
                - deque: State vector history 
                - deque: Timestamp history
                - deque: Covariance matrix history
                
        Note:
            Returns the actual deque objects, not lists. Each deque contains
            up to maxlen entries.
        """
        return self._state, self._timestamp, self._covariance

    def __repr__(self) -> str:
        """
        Return a string representation of the track.
        
        Returns:
            str: String in format "Track {id}: {stage_name}"
        """
        return f'Track {self.id}: {self.stage.name}'
