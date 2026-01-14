import logging
import sys
from pathlib import Path
from loguru import logger

class LogConfig:
    """Logging configuration for the application"""
    
    def __init__(self, log_level: str = "INFO", log_file: str = None):
        # Validate log level, default to INFO if invalid
        valid_levels = ['TRACE', 'DEBUG', 'INFO', 'SUCCESS', 'WARNING', 'ERROR', 'CRITICAL']
        self.log_level = log_level.upper() if log_level.upper() in valid_levels else "INFO"
        self.log_file = log_file
        
    def setup_logging(self):
        """Configure loguru logger"""
        # Remove default handler
        logger.remove()
        
        # Add console handler
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
            level=self.log_level,
            colorize=True
        )
        
        # Add file handler if specified
        if self.log_file:
            log_path = Path(self.log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.add(
                self.log_file,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} - {message}",
                level=self.log_level,
                rotation="10 MB",
                retention="30 days",
                compression="zip"
            )
        
        return logger