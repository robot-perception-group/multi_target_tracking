# Standard library imports
from collections import deque
import logging
from typing import Optional, TYPE_CHECKING

# Third party imports
import numpy as np

# Local application imports
from .track import Track, TrackStage
from .track_scoring import TrackScoring

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement

logger = logging.getLogger(__name__)

class MNLogic(TrackScoring):
    """
    M/N Logic implementation for track management.
    
    This logic tracks missed detections in a fixed interval window.
    A track is confirmed or deleted based on the number of missed detections.
    
    Attributes:
        del_tentative: Number of missed detections to delete a tentative track
        del_confirmed: Number of missed detections to delete a confirmed track
        confirm_tentative: Number of detections needed to confirm a tentative track
        intervall: Size of the sliding window for tracking missed detections
    """
    
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """Initialize the M/N Logic with configuration parameters from YAML file."""
        super().__init__(yaml_file)
        self.del_tentative: int = self.params.get_param('MN_del_tentative')
        self.del_confirmed: int = self.params.get_param('MN_del_confirmed')
        self.confirm_tentative: int = self.params.get_param('MN_confirm_tentative')
        self.intervall: int = self.params.get_param('MN_intervall')
        self.score_interp_possible = False
        
    def update_score(
        self, track: Track, measurement: Optional["PosMeasurement"] = None
    ) -> Track:
        """
        Update track stage based on measurement data.
        
        Uses a sliding window approach to count missed detections and make 
        decisions about confirming or deleting tracks.
        
        Args:
            track: The track to update
            measurement: The current measurement data, or None if no detection
            
        Returns:
            Track: Updated track instance with potentially modified stage
        """
        if track.stage not in [TrackStage.TENTATIVE, TrackStage.CONFIRMED]:
            return track
        
        # Initialize score deque if not already done
        if type(track.score) is not deque:
            track.score = deque([0], maxlen=self.intervall)
        if measurement == None:
            track.score.append(1)
        else:
            track.score.append(0)
        if track.stage == TrackStage.CONFIRMED:
            if np.sum(track.score) >= self.del_confirmed:
                track.stage = TrackStage.ARCHIVED
        elif track.stage == TrackStage.TENTATIVE:
            if np.sum(track.score) >= self.del_tentative:
                track.stage = TrackStage.DELETED
            elif (np.sum(track.score) <= self.confirm_tentative) and (len(track.score) >= self.intervall):
                track.stage = TrackStage.CONFIRMED
        return track