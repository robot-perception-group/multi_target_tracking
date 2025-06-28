"""
3D Kalman Filter implementation for position tracking.

This module provides a Kalman filter implementation that inherits from BasicFilter,
designed for tracking objects in 3D space. The filter maintains and updates state 
estimates of position and velocity vectors in 3D space.

Key features:
- 6-dimensional state vector (3D position, 3D velocity)
- Velocity decay model to handle object dynamics
- Configurable process and measurement noise parameters
- Standard Kalman filter prediction and update steps
"""
# standard library imports
import logging
from typing import Tuple, Optional, TYPE_CHECKING

# third-party imports
import numpy as np
from numpy.typing import NDArray

# local application imports
from .basic_filter import BasicFilter

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement

logger = logging.getLogger(__name__)


class KFTrack(BasicFilter):
    """
    3D Kalman Filter for position tracking.

    This filter implements a standard Kalman filter that tracks:
    - Position (x, y, z) in 3D space
    - Velocity (vx, vy, vz) in 3D space
    
    The filter uses a motion model with velocity decay to represent object 
    dynamics where velocity naturally decreases over time when no measurements 
    are available. Parameters are loaded from a configuration file to allow
    easy tuning without code changes.

    State vector structure: [x, y, z, vx, vy, vz]^T
    """
    
    def __init__(self, yaml_file: Optional[str] = None) -> None:
        """
        Initialize the Kalman Filter with parameters from configuration.
        
        Loads filter parameters from the YAML configuration file and sets up
        the matrices and thresholds needed for operation. The configuration 
        includes noise parameters, velocity decay settings, and other 
        filter-specific parameters.
        """
        super().__init__(yaml_file)

        self.initialize_static_matrices()

        # initialize parameters
        self.velocity_decay_time = self.params.get_param('velocityDecayTime')
    
    def initialize_static_matrices(self):
        """
        Initialize static matrices used in filter calculations.
        
        Sets up the measurement matrix (H), identity matrix (I), and process noise
        covariance matrix (R) based on configuration parameters. These matrices
        remain constant throughout the filter's operation.
        
        Returns:
            bool: True if initialization is successful
        """
        # Identity matrix
        self.I = np.eye(6)
        
        # Measurement matrix for self measurements
        self.H = np.bmat([
            [np.eye(3), np.zeros((3, 3))],
        ])
        
        # Get noise parameters
        noisePosXVar = self.params.get_param('noisePosXVar')
        noisePosYVar = self.params.get_param('noisePosYVar') 
        noisePosZVar = self.params.get_param('noisePosZVar')
        noiseVelXVar = self.params.get_param('noiseVelXVar')
        noiseVelYVar = self.params.get_param('noiseVelYVar')
        noiseVelZVar = self.params.get_param('noiseVelZVar')

        # Measurement noise covariance matrix
        self.R = np.diag([
            noisePosXVar, noisePosYVar, noisePosZVar,
            noiseVelXVar, noiseVelYVar, noiseVelZVar,
        ])
        return True

    def predict(
        self, 
        state: NDArray[np.float64], 
        cov: NDArray[np.float64], 
        delta_t: float
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform Kalman filter prediction step.
        
        Projects the state and covariance forward in time using the motion model
        with velocity decay. The prediction accounts for elapsed time since the
        last update and applies process noise accordingly.
                
        Args:
            state: Current state vector (6x1) [x, y, z, vx, vy, vz]^T
            cov: Current state covariance matrix (6x6)
            delta_t: Time elapsed since last update in seconds
            
        Returns:
            tuple:
                - NDArray[np.float64]: Predicted state vector
                - NDArray[np.float64]: Predicted state covariance matrix
        """
        # decreasing velocity model
        velocity_decay_to = 0.1
        velocity_decay_alpha = np.power(velocity_decay_to, 1.0 / self.velocity_decay_time)
        velocity_decay_factor = np.power(velocity_decay_alpha, delta_t)
        velocity_integral_factor = (velocity_decay_factor - 1) / np.log(velocity_decay_alpha)

        # Fix array operations to use proper indexing
        state[0:3] += state[3:6] * velocity_integral_factor
        state[3:6] *= velocity_decay_factor

        # Update covariance matrix
        G = self.populate_jacobian_g(delta_t)
        cov = G @ cov @ G.T + delta_t * self.R
        return state, cov

    def update(
        self, 
        state: NDArray[np.float64], 
        cov: NDArray[np.float64], 
        measurement: "PosMeasurement", 
        ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Perform Kalman filter update step using provided measurement.
        
        Incorporates a new position measurement to correct the predicted state.
        Computes the optimal Kalman gain to balance between the prediction and
        the measurement based on their respective uncertainties.
                
        Args:
            state: Current state vector (6x1) [x, y, z, vx, vy, vz]^T
            cov: Current state covariance matrix (6x6)
            measurement: Position measurement with timestamp and covariance
            
        Returns:
            tuple:
                - NDArray[np.float64]: Updated state vector
                - NDArray[np.float64]: Updated state covariance matrix
        """
        Q = measurement.covariance
        res = measurement.position - state[0:3]  # residual
        
        # Calculate Kalman gain
        K = cov @ self.H.T @ np.linalg.inv(self.H @ cov @ self.H.T + Q)
        # Update state
        state = state + K @ res
        # Update covariance
        cov = (self.I - K @ self.H) @ cov
        return state, cov

    def populate_jacobian_g(self, delta_t: float) -> NDArray[np.float64]:
        """
        Populate the state transition Jacobian matrix G.
        
        Creates the Jacobian matrix that linearizes the state transition function
        at the current time step. This matrix is used to propagate the state
        covariance during the prediction step.
                
        Args:
            delta_t: Time elapsed since last update in seconds
            
        Returns:
            NDArray[np.float64]: The populated Jacobian G matrix (6x6)
        """
        self.G = np.bmat([
            [np.eye(3), np.eye(3)*delta_t],
            [np.zeros((3, 3)), np.eye(3)],
        ])
        return self.G