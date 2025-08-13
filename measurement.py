# Standard library imports
from typing import Optional

# Third-party imports
import numpy as np
from numpy.typing import NDArray
import pandas as pd

# Local application imports

class PosMeasurement:
    def __init__(self, 
                 data: Optional[pd.Series] = None, 
                 position: Optional[NDArray[np.float64]] = None, 
                 covariance: Optional[NDArray[np.float64]] = None,
                 id: Optional[NDArray[np.float64]] = None,
                 ):
        """Initialize a position measurement object.

        The measurement can be initialized in two ways:
        1. From a pandas Series containing measurement data
        2. Directly with position and covariance values

        Args:
            data: A pandas Series containing measurement data with time, position (x,y,z),
                and covariance entries.
            position: A 3D position vector [x, y, z] as numpy array.
            covariance: A 3x3 position covariance matrix.
            id: Optional identifier for the measurement.

        Raises:
            ValueError: If neither data nor all of position and covariance are provided.
        """
        # Initialize from pandas Series
        if data is not None:
            self.position: NDArray[np.float64] = np.array([
                data['x'],
                data['y'],
                data['z']
            ]).reshape(-1, 1)
            
            self.covariance: NDArray[np.float64] = np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    self.covariance[i,j] = data[f'covariance_{i*6 + j}']
        
        # Initialize with direct values if provided
        elif position is not None and covariance is not None:
            self.position: NDArray[np.float64] = position.reshape(-1, 1)
            self.covariance: NDArray[np.float64] = covariance
        else:
            raise ValueError("Either provide 'data' or all of 'position', 'covariance'")
        
        # Optional identifier for the animal (e.g. association probability based on pattern like zebra stripes)
        self.id: NDArray[np.float64] = id
    
    def __str__(self) -> str:
        """Get a string representation of the measurement.

        Returns:
            str: A human-readable description of the measurement.
        """
        if self.id is not None:
            return f"Measurement(pos={self.position}, cov={self.covariance}, id={self.id})"
        return f"Measurement(pos={self.position}, cov={self.covariance})"

class PosVelMeasurement(PosMeasurement):
    def __init__(self, 
                 data: Optional[pd.Series] = None,  
                 position: Optional[NDArray[np.float64]] = None, 
                 velocity: Optional[NDArray[np.float64]] = None, 
                 covariance: Optional[NDArray[np.float64]] = None,
                 id: Optional[NDArray[np.float64]] = None
                 ):
        """Initialize a position and velocity measurement object.

        The measurement can be initialized in two ways:
        1. From a pandas Series containing measurement data
        2. Directly with timestamp, position, velocity, and covariance values

        Args:
            data: A pandas Series containing measurement data with time, position (x,y,z),
                velocity (vx,vy,vz), and covariance entries.
            position: A 3D position vector [x, y, z] as numpy array.
            velocity: A 3D velocity vector [vx, vy, vz] as numpy array.
            covariance: A 6x6 state covariance matrix combining position and velocity.
            id: Optional identifier for the measurement.

        Raises:
            ValueError: If neither data nor all required parameters are provided.
        """
        # Initialize from pandas Series
        if data is not None:
            self.position = np.array([
                data['x'],
                data['y'],
                data['z']
            ]).reshape(-1, 1)
            
            self.velocity = np.array([
                data['vx'] if 'vx' in data else 0.0,
                data['vy'] if 'vy' in data else 0.0,
                data['vz'] if 'vz' in data else 0.0
            ]).reshape(-1, 1)
            
            # Extract full 6x6 covariance
            self.covariance = np.zeros((6, 6))
            for i in range(6):
                for j in range(6):
                    self.covariance[i, j] = data.get(
                        f'covariance_{i*6 + j}', 0.0)
        
        # Initialize with direct values if provided
        elif position is not None and velocity is not None:
            # Initialize with direct values
            self.position = position.reshape(-1, 1)
            self.velocity = velocity.reshape(-1, 1)
            self.covariance = (covariance if covariance is not None 
                              else np.zeros((6, 6)))
        else:
            raise ValueError("Either provide 'data' or all required parameters")
        
        # Optional identifier for the animal (e.g. association probability based on pattern like zebra stripes)
        self.id = id
    
    @property
    def position_covariance(self) -> NDArray[np.float64]:
        """Get the position covariance submatrix.

        Returns:
            np.ndarray: The 3x3 position covariance matrix (top-left block of full 
                covariance).
        """
        return self.covariance[0:3, 0:3]
    
    @property
    def velocity_covariance(self) -> NDArray[np.float64]:
        """Get the velocity covariance submatrix.

        Returns:
            np.ndarray: The 3x3 velocity covariance matrix (bottom-right block of full 
                covariance).
        """
        return self.covariance[3:6, 3:6]
    
    @property
    def position_velocity_cross_covariance(self) -> NDArray[np.float64]:
        """Get the position-velocity cross-covariance submatrix.

        Returns:
            np.ndarray: The 3x3 cross-covariance matrix between position and velocity 
                (top-right block of full covariance).
        """
        return self.covariance[0:3, 3:6]
    
    def __str__(self) -> str:
        """Get a string representation of the measurement.

        Returns:
            str: A human-readable description of the measurement with position and velocity.
        """
        if self.id is not None:
            return f"Measurement(pos={self.position}, cov={self.covariance}, id={self.id})"
        return f"Measurement(pos={self.position}, cov={self.covariance})"
