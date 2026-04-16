"""
utils/config.py - Configuration management
"""
import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass

# FIX 2: Resolve config path relative to THIS file so it works regardless of
#         the current working directory (local dev, Docker, pytest, etc.).
#         utils/config.py -> parent -> utils/ -> parent -> project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = str(_PROJECT_ROOT / "configs" / "config.yaml")


class ConfigLoader:
    """Load and manage YAML configuration with environment variable overrides."""

    def __init__(self, config_path: str = _DEFAULT_CONFIG):
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r") as f:
            self._config = yaml.safe_load(f)
        self._apply_env_overrides()

    def _apply_env_overrides(self) -> None:
        """Override config values with environment variables."""
        env_map = {
            "STOCKAI_API_PORT": ("api", "port"),
            "STOCKAI_LOG_LEVEL": ("app", "log_level"),
            "STOCKAI_MODEL_DIR": ("training", "model_dir"),
            "NEWS_API_KEY": ("sentiment", "news_api_key"),
        }
        for env_var, path in env_map.items():
            val = os.getenv(env_var)
            if val:
                section, key = path
                if section in self._config:
                    self._config[section][key] = val

    def get(self, section: str, key: Optional[str] = None, default: Any = None) -> Any:
        """Get configuration value."""
        if key is None:
            return self._config.get(section, default)
        return self._config.get(section, {}).get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._config[key]


# Global config instance
_config: Optional[ConfigLoader] = None


def get_config(config_path: str = _DEFAULT_CONFIG) -> ConfigLoader:
    """Get singleton config instance."""
    global _config
    if _config is None:
        _config = ConfigLoader(config_path)
    return _config
