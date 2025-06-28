"""
3D Kalman Filter implementation for offset tracking.
"""
# standard library imports
import logging
from typing import Tuple, Optional

# third-party imports
import numpy as np
from numpy.typing import NDArray

# local application imports
from .basic_filter import BasicFilter

logger = logging.getLogger(__name__)


class KFOffset(BasicFilter):
    """
    3D Kalman Filter for position tracking with offset estimation.

        This filter implements a Kalman filter that tracks:
    - Offset (ox, oy, oz)
    """
    
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the Kalman Filter with parameters from configuration.
        
        Loads filter parameters from configuration file and sets up
        matrices and thresholds needed for operation.
        """
        super().__init__(yaml_file)

        # initialize state and covariance matrices
        self.state = np.zeros((3, 1))
        self.cov = np.eye(3) * 1e-3  # small initial covariance
        self.timestamp = 0.0

        self.initialize_static_matrices()

        # initialize parameters
        self.reset_time_threshold = self.params.get_param('resetTimeThreshold')
        self.offset_decay_time = self.params.get_param('offsetDecayTime')
        pos_global_offset_bias_x = self.params.get_param('posGlobalOffsetBiasX')
        pos_global_offset_bias_y = self.params.get_param('posGlobalOffsetBiasY')
        pos_global_offset_bias_z = self.params.get_param('posGlobalOffsetBiasZ')
        self.global_offset_bias = np.array([
            pos_global_offset_bias_x, 
            pos_global_offset_bias_y, 
            pos_global_offset_bias_z
        ]).reshape(-1, 1)
    
    def initialize_static_matrices(self):
        """
        Initialize static matrices used in filter calculations.
        
        Sets up measurement matrices, identity matrix, and process noise
        covariance matrix based on configuration parameters.
        
        Returns:
            bool: True on successful initialization
        """
        # Identity matrix
        self.I = np.eye(3)
        
        # Measurement matrix for self measurements
        self.H = np.eye(3)

        # State transition jacobian matrix
        self.G = np.eye(3)
        
        # Get noise parameters
        noiseOffXVar = self.params.get_param('noiseOffXVar')
        noiseOffYVar = self.params.get_param('noiseOffYVar')
        noiseOffZVar = self.params.get_param('noiseOffZVar')

        # Measurement noise covariance matrix
        self.R = np.diag([noiseOffXVar, noiseOffYVar, noiseOffZVar])
        return True

    def predict(
        self, 
        timestamp: float
        ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform Kalman filter prediction step.
                
        Args:
            timestamp: Current timestamp
            
        Returns:
            tuple:
                - NDArray[np.float64]: Predicted state vector
                - NDArray[np.float64]: Predicted state covariance matrix
                        """
        # Update timestamp
        delta_t = timestamp - self.timestamp
        self.timestamp = timestamp

        # decreasing offset model
        offset_decay_to = 0.1
        offset_decay_alpha = np.power(offset_decay_to, 1.0 / self.offset_decay_time)
        offset_decay_factor = np.power(offset_decay_alpha, delta_t)
        
        self.state = self.global_offset_bias + (self.state - self.global_offset_bias) * offset_decay_factor

        # Update covariance matrix
        self.cov = self.G @ self.cov @ self.G.T + delta_t * self.R
        return self.state, self.cov

    def update(
            self, 
            meas: NDArray[np.float64],
            meas_cov: NDArray[np.float64]
            ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform Kalman filter update step using provided measurement.
                
        Args:
            meas: Measurement vector for offset (3x1)
            meas_cov: Measurement covariance matrix (3x3)
            
        Returns:
            tuple:
                - NDArray[np.float64]: Updated state vector (3x1)
                - NDArray[np.float64]: Updated state covariance matrix (3x3)
        """
        res = meas - self.state
        # Calculate Kalman gain
        K = self.cov @ self.H.T @ np.linalg.inv(self.H @ self.cov @ self.H.T + meas_cov)
        # Update state
        self.state = self.state + K @ res
        # Update covariance
        self.cov = (self.I - K @ self.H) @ self.cov
        return self.state, self.cov