"""
Standalone implementation of a 3D Kalman Filter for position tracking.

This module provides a self-contained implementation of a Kalman filter
for tracking objects in 3D space, handling both self-measurements and
measurements from other objects, with built-in offset management.
"""
# standard library imports
import logging
from pathlib import Path
import os
from typing import Tuple, TYPE_CHECKING

# third-party imports
import numpy as np

# local application imports
from ..gaters import SimpleMahalanobisGater
from ..parameterManager import ParameterManager

if TYPE_CHECKING:
    # Only used for type hints
    from ..measurement import PosMeasurement

logger = logging.getLogger(__name__)


class KF3D_standalone:
    """
    Standalone 3D Kalman Filter implementation for position tracking.
    
    This filter maintains a state vector with 9 components:
    - Position (x, y, z)
    - Velocity (vx, vy, vz)
    - Offset (ox, oy, oz)
    
    It handles prediction and update steps, with different treatment for
    self-measurements vs. measurements from other objects.
    """
    
    def __init__(self):
        """
        Initialize the Kalman Filter with default parameters.
        
        Loads parameters from configuration file, initializes matrices,
        and sets up the gater for measurement validation.
        """
        yaml_file = os.path.join(Path(__file__).absolute().parents[1], "cfg/mtt_config.yaml")
        self.params = ParameterManager(yaml_file)

        self.initialize_static_matrices()
        self.initialize_filter()
        self.gater = SimpleMahalanobisGater()

    def initialize_filter(self):
        """
        Initialize the Kalman filter state and parameters.
        
        Sets initial state vector and covariance matrix, and loads various
        filter parameters from the configuration.
        
        Returns:
            bool: True on successful initialization
        """
        # Set initial state
        self.set_unknown_initial()

        # initialize parameters
        self.reset_time_threshold = self.params.get_param('resetTimeThreshold')
        self.velocity_decay_time = self.params.get_param('velocityDecayTime')
        self.offset_decay_time = self.params.get_param('offsetDecayTime')
        pos_global_offset_bias_x = self.params.get_param('posGlobalOffsetBiasX')
        pos_global_offset_bias_y = self.params.get_param('posGlobalOffsetBiasY')
        pos_global_offset_bias_z = self.params.get_param('posGlobalOffsetBiasZ')
        self.global_offset_bias = np.array([
            pos_global_offset_bias_x, 
            pos_global_offset_bias_y, 
            pos_global_offset_bias_z
        ]).reshape(-1, 1)
        return True
    
    def set_unknown_initial(self):
        """
        Set initial unknown state with default uncertainty values.
        
        Initializes the state vector to zeros and sets the covariance matrix
        with uncertainty values from configuration.
        
        Returns:
            bool: True on successful initialization
        """
        # Set initial state
        self.state = np.zeros(9).reshape(-1, 1)
        initial_uncertainty_pos_xy = self.params.get_param('initialUncertaintyPosXY')
        initial_uncertainty_pos_z = self.params.get_param('initialUncertaintyPosZ')
        initial_uncertainty_vel_xy = self.params.get_param('initialUncertaintyVelXY')
        initial_uncertainty_vel_z = self.params.get_param('initialUncertaintyVelZ')
        initial_uncertainty_offset_xy = self.params.get_param('initialUncertaintyOffsetXY')
        initial_uncertainty_offset_z = self.params.get_param('initialUncertaintyOffsetZ')
        # Set initial covariance matrix
        self.cov = np.diag([
            initial_uncertainty_pos_xy, initial_uncertainty_pos_xy, initial_uncertainty_pos_z,
            initial_uncertainty_vel_xy, initial_uncertainty_vel_xy, initial_uncertainty_vel_z,
            initial_uncertainty_offset_xy, initial_uncertainty_offset_xy, initial_uncertainty_offset_z
        ])
        return True
    
    def initialize_static_matrices(self):
        """
        Initialize static matrices used in the filter calculations.
        
        Sets up measurement matrices, identity matrix, and process noise
        covariance matrix based on configuration parameters.
        
        Returns:
            bool: True on successful initialization
        """
        # Identity matrix
        self.I = np.eye(9)
        
        # Measurement matrix for self measurements
        self.Hself = np.bmat([
            [np.eye(3),         np.zeros((3, 3)),   np.zeros((3, 3))],
            [np.zeros((3, 3)),  np.zeros((3, 3)),   np.eye(3)],
        ])

        # Measurement matrix for other measurements
        self.Hother = np.bmat([
            [np.eye(3),         np.zeros((3, 3)), np.zeros((3, 3))],
            [np.zeros((3, 3)),  np.zeros((3, 3)), np.zeros((3, 3))],
        ])
        
        # Get noise parameters
        noisePosXVar = self.params.get_param('noisePosXVar')
        noisePosYVar = self.params.get_param('noisePosYVar') 
        noisePosZVar = self.params.get_param('noisePosZVar')
        noiseVelXVar = self.params.get_param('noiseVelXVar')
        noiseVelYVar = self.params.get_param('noiseVelYVar')
        noiseVelZVar = self.params.get_param('noiseVelZVar')
        noiseOffXVar = self.params.get_param('noiseOffXVar')
        noiseOffYVar = self.params.get_param('noiseOffYVar')
        noiseOffZVar = self.params.get_param('noiseOffZVar')

        # Measurement noise covariance matrix
        self.R = np.diag([
            noisePosXVar, noisePosYVar, noisePosZVar,
            noiseVelXVar, noiseVelYVar, noiseVelZVar,
            noiseOffXVar, noiseOffYVar, noiseOffZVar
        ])
        return True

    def predict(self, delta_t: float):
        """
        Perform Kalman filter prediction step using specified time delta.
        
        Updates state and covariance based on motion model with velocity
        and offset decay over time.
        
        Args:
            delta_t (float): Time elapsed since last update in seconds
            
        Returns:
            bool: True if prediction successful, False if filter was reset
        """
        if delta_t > self.reset_time_threshold:
            Warning(f"Long time since last update ({delta_t} seconds). Resetting filter...")
            self.initialize_filter()
            return False
        
        # decreasing velocity model
        velocity_decay_to = 0.1
        velocity_decay_alpha = np.power(velocity_decay_to, 1.0 / self.velocity_decay_time)
        velocity_decay_factor = np.power(velocity_decay_alpha, delta_t)
        velocity_integral_factor = (velocity_decay_factor - 1) / np.log(velocity_decay_alpha)

        # Fix array operations to use proper indexing
        self.state[0:3] += self.state[3:6] * velocity_integral_factor
        self.state[3:6] *= velocity_decay_factor

        # decreasing offset model
        offset_decay_to = 0.1
        offset_decay_alpha = np.power(offset_decay_to, 1.0 / self.offset_decay_time)
        offset_decay_factor = np.power(offset_decay_alpha, delta_t)
        
        self.state[6:9] = self.global_offset_bias + (self.state[6:9] - self.global_offset_bias) * offset_decay_factor

        # Update covariance matrix
        G = self.populate_jacobian_g(delta_t)
        self.cov = G @ self.cov @ G.T + delta_t * self.R
        return True

    def update(self, measurement: "PosMeasurement", is_self: bool) -> Tuple[np.ndarray, np.ndarray]:
        """Perform Kalman filter update step with the provided measurement.
        
        Updates the state estimate using standard Kalman filter equations.
        Applies gating for self-measurements to reject outliers.
        
        Args:
            measurement: Position measurement with covariance
            is_self: Whether measurement is from the same object (True)
                    or from another object (False)
                    
        Returns:
            Tuple:
                - numpy.ndarray: Updated state vector (9x1)
                - numpy.ndarray: Updated state covariance matrix (9x9)
                
        Notes:
            - Self-measurements include offset corrections
            - Measurements outside the gate will be ignored
            - Different measurement matrices are used for self vs. other measurements
        """
        # Check if measurement is within gate
        if is_self:
            if not self.gater.gate(self.state[:3], self.cov[:3, :3], measurement.position):
                logger.warning("Measurement outside gate. Ignoring...")
                return self.state, self.cov
            
        # for now set measured offset to 0
        measured_offset_x = 0.0
        measured_offset_y = 0.0
        measured_offset_z = 0.0
        meas = np.concatenate([
            measurement.position,
            np.array([measured_offset_x, measured_offset_y, measured_offset_z]).reshape(-1, 1)
        ])

        # Select measurement matrix
        H = self.Hself if is_self else self.Hother

        Q = np.bmat([
            [measurement.covariance, np.zeros((3, 3))],
            [np.zeros((3, 3)), self.cov[6:, 6:]+measurement.covariance]
        ])
        
        # Calculate Kalman gain
        K = self.cov @ H.T @ np.linalg.inv(H @ self.cov @ H.T + Q)
        # Update state
        # TODO: Use variable for predicted state instead of self.state
        # TODO: to be able to use update independent of predict
        predicted_meas = np.concatenate([self.state[0:3], self.state[6:9]])
        self.state = self.state + K @ (meas - predicted_meas)
        # Update covariance
        self.cov = (self.I - K @ H) @ self.cov
        return self.state, self.cov

    def populate_jacobian_g(self, delta_t):
        """
        Populate the state transition Jacobian matrix G.
        
        Creates the Jacobian matrix used in covariance prediction based on
        the specified time delta.
        
        Args:
            delta_t (float): Time elapsed since last update in seconds
            
        Returns:
            numpy.ndarray: The populated Jacobian G matrix
        """
        self.G = np.bmat([
            [np.eye(3), np.eye(3)*delta_t, np.zeros((3, 3))],
            [np.zeros((3, 3)), np.eye(3), np.zeros((3, 3))],
            [np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)]
        ])
        return self.G
