# Standard library imports
from abc import ABC, abstractmethod
import os
from pathlib import Path
from typing import Tuple, Optional, TYPE_CHECKING

# Third-party imports
import numpy as np
from numpy.typing import NDArray

# Local application imports
from ..parameterManager import ParameterManager


if TYPE_CHECKING:
    # Local application imports - only used for type hints
    from ..measurement import PosMeasurement

class BasicFilter(ABC):
    """Abstract base class defining the interface for tracking filters.
    
    This class serves as a template for implementing specific filtering algorithms
    such as Kalman Filter, Extended Kalman Filter, etc. All concrete filter
    implementations should inherit from this class and implement the required methods.
    """
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the gater with a configuration file.
        
        Args:
            yaml_file: Path to configuration file (Optional)
        """
        if yaml_file is None:
            yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        self.params = ParameterManager(yaml_file)

    @abstractmethod
    def predict(
        self, 
        state: NDArray[np.float64], 
        cov: NDArray[np.float64], 
        delta_t: float
        ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict the next state and covariance using the process model.
        
        Args:
            state: Current state vector
            cov: Current state covariance matrix
            delta_t: Time difference since last update in seconds
            
        Returns:
            Tuple containing the predicted state and covariance
        """
        pass

    @abstractmethod
    def update(
        self, 
        state: NDArray[np.float64], 
        cov: NDArray[np.float64], 
        measurement: "PosMeasurement", 
        ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Update the state and covariance using the provided measurement.
        
        Args:
            state: Current state vector
            cov: Current state covariance matrix
            measurement: Position measurement used for update
            
        Returns:
            Tuple containing the updated state and covariance
        """
        pass
