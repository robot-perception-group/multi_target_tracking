# Standard library imports
from abc import ABC, abstractmethod
import os
from pathlib import Path
import logging
from typing import Optional, TYPE_CHECKING

# Third party imports

# Local application imports
from .track import Track
from ..parameterManager import ParameterManager

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement

logger = logging.getLogger(__name__)

# Define the common interface for track logic.
class TrackScoring(ABC):
    """
    Abstract base class for track scoring.
    """
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the gater with a configuration file.
        If no file is provided, it defaults to a standard configuration path.
        """
        if yaml_file is None:
            yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        self.params = ParameterManager(yaml_file)
        self.score_interp_possible = False

    @abstractmethod
    def update_score(
        self, track: Track, measurement: Optional["PosMeasurement"] = None
    ) -> Track:
        """
        Update track state based on measurement.
        
        Args:
            track: The track to update
            measurement: The current measurement data, or None if no measurement is available
            
        Returns:
            Track: Updated track instance
        """
        pass