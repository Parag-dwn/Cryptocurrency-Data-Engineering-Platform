
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv
import os
import re


class Config:
    """Configuration management class"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        
        # Load environment variables first
        load_dotenv()
        
        # Load configuration
        self._load_config()
        
    def _load_config(self):
        """Load configuration from YAML file"""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                content = f.read()
                
                # Replace ${VAR} with environment variables
                content = self._substitute_env_vars(content)
                
                self.config = yaml.safe_load(content)
        else:
            # Use default configuration if file doesn't exist
            self.config = self._get_default_config()
    
    def _substitute_env_vars(self, content: str) -> str:
        """
        Replace ${VAR} patterns with environment variables
        
        Args:
            content: YAML content with ${VAR} patterns
            
        Returns:
            Content with substituted values
        """
        pattern = re.compile(r'\$\{([^}]+)\}')
        
        def replacer(match):
            var_name = match.group(1)
            return os.getenv(var_name, match.group(0))
        
        return pattern.sub(replacer, content)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'data': {
                'raw_path': './data/raw',
                'processed_path': './data/processed',
                'features_path': './data/features',
                'models_path': './data/models'
            },
            'processing': {
                'handle_missing': 'forward_fill',
                'outlier_detection': True,
                'outlier_method': 'iqr'
            },
            'database': {
                'type': 'sqlite',
                'name': './data/crypto_analytics.db'
            },
            'models': {
                'train_test_split': 0.8,
                'random_seed': 42
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000
            },
            'logging': {
                'level': 'INFO',
                'file': './logs/app.log'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dots)
        
        Args:
            key: Configuration key (e.g., 'data.raw_path')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def get_env(self, key: str, default: Any = None) -> Any:
        """
        Get environment variable
        
        Args:
            key: Environment variable name
            default: Default value if not found
            
        Returns:
            Environment variable value
        """
        return os.getenv(key, default)


# Create global config instance with error handling
try:
    config = Config()
except Exception as e:
    print(f"Warning: Could not load config file, using defaults: {e}")
    config = Config.__new__(Config)
    config.config = Config._get_default_config(config)


# # Export setup_logger for convenience
# from .logging_config import setup_logger

# __all__ = ['config', 'setup_logger', 'Config', 'LogConfig']