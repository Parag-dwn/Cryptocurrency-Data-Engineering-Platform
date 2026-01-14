
__version__ = "1.0.0"
__author__ = "Crypto Analytics Team"
__license__ = "MIT"

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Package exports
__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "PROJECT_ROOT"
]