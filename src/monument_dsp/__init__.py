"""MOM Studios — Open-source N-way active speaker Spinorama, crossover & room EQ pipeline."""

from .config import ConfigError, SpeakerConfig, load_config

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ConfigError",
    "SpeakerConfig",
    "load_config",
]
