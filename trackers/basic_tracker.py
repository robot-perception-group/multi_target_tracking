# Standard library imports
from abc import ABC, abstractmethod
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # Only used for type hints
    from ..likelihoods import BasicLikelihood
    from ..filters.basic_filter import BasicFilter
    from ..gaters import BasicGater
    from ..measurement import PosMeasurement
    from ..track.track import Track, TrackStage
    from ..track.track_scoring import TrackScoring


class BasicTracker(ABC):
    """
    Abstract base class for tracking objects.
    
    This class defines the basic structure of a tracker with components for
    filtering, association, and gating. Concrete implementations should provide
    specific functionality for these components.
    
    Attributes:
        filter: Component for state estimation and prediction
        likelihood: Component for calculating likelihoods between measurements and tracks
        gater: Component for gating/validating measurement-to-track assignments
    """
    
    def __init__(
        self,
        filter_obj: "BasicFilter",
        likelihood: "BasicLikelihood",
        gater: "BasicGater",
        track_logic: Optional["TrackScoring"] = None,
        yaml_file: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the tracker with its core components.
        
        Args:
            filter_obj: Component for state estimation and prediction
            likelihood: Component for calculating likelihoods between measurements and tracks
            gater: Component for gating/validating measurements
            track_logic: Component for managing track lifecycle and scoring (optional)
            yaml_file: Path to configuration file (optional)
            **kwargs: Additional tracker-specific parameters
        """
        self.yaml_file = yaml_file
        self.filter: BasicFilter = filter_obj
        self.likelihood: BasicLikelihood = likelihood
        self.gater: BasicGater = gater
        self.tracks: List[Track] = []
        self.track_logic: TrackScoring = track_logic
        
    @abstractmethod
    def evaluate(self, measurements: List["PosMeasurement"]):
        """
        Process new measurements and update tracker state.
        
        This method should implement the core tracking logic:
        - Prediction
        - Gating measurements against existing tracks
        - Associating measurements to tracks
        - Updating tracks with measurements
        - Managing track creation and deletion
        
        Args:
            measurements: List of new measurements to process
        """
        pass
    
    def get_confirmed_tracks(self) -> List["Track"]:
        """
        Return the current list of active tracks.
        
        Returns:
            List of current tracks
        """
        return [track for track in self.tracks if track.stage == TrackStage.CONFIRMED]
    
    def get_tentative_tracks(self) -> List["Track"]:
        """
        Return the current list of tentative tracks.
        
        Returns:
            List of current tentative tracks
        """
        return [track for track in self.tracks if track.stage == TrackStage.TENTATIVE]
