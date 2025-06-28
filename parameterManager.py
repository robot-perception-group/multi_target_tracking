import yaml
from typing import Dict, Any, Optional

class ParameterManager:
    """Manages loading and saving of parameters from YAML files.
    
    Attributes:
        yaml_file (str): Absolute path to the YAML parameter file
        params (Dict[str, Any]): Dictionary containing loaded parameters
    """
    
    def __init__(self, yaml_file: str):
        """Initialize ParameterManager with path to YAML file.
        
        Args:
            yaml_file: Path to YAML file (absolute or relative to current directory)
        """
        self.yaml_file = yaml_file
        self.params: Dict[str, Any] = {}
        self.load_parameters()

    def load_parameters(self) -> None:
        """Load parameters from YAML file.
        
        Raises:
            FileNotFoundError: If parameter file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        try:
            with open(self.yaml_file, 'r') as f:
                self.params = yaml.safe_load(f)
            if self.params is None:
                self.params = {}
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing YAML file {self.yaml_file}: {e}")

    def get_param(self, name: str, default: Any = None) -> Optional[Any]:
        """Get parameter value with optional default.
        
        Args:
            name: Parameter name
            default: Default value if parameter doesn't exist
            
        Returns:
            Parameter value or default if not found
        """
        return self.params.get(name, default)

    def set_param(self, name: str, value: Any) -> None:
        """Set parameter value at runtime.
        
        Args:
            name: Parameter name
            value: New parameter value
            
        Raises:
            KeyError: If parameter doesn't exist
        """
        if name in self.params:
            self.params[name] = value
        else:
            raise KeyError(f"Parameter '{name}' does not exist")

    def save_parameters(self) -> None:
        """Save current parameters back to YAML file.
        
        Raises:
            IOError: If file cannot be written
        """
        try:
            with open(self.yaml_file, 'w') as f:
                yaml.dump(self.params, f, default_flow_style=False)
        except IOError as e:
            raise IOError(f"Error writing to file {self.yaml_file}: {e}")
