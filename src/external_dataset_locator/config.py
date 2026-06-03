"""Configuration for external dataset locator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LocatorConfig:
    """
    Defines required and optional fields in a single dataclass,
    providing one place to manage every tunable setting.
    """
    # Required (passed in from outside)
    base_url: str
    llm_model: str
    max_context_chars: int

    # Optional defaults
    http_timeout_seconds: float = 10.0
    http_max_retries: int = 2
    http_user_agent: str = "SciDBExtract-ExternalDatasetLocator/0.1 (contact: openalex@example.com)"
    openalex_email: str = "openalex@example.com"
    openalex_high_impact_threshold: float = 5.0
    github_token: str | None = None
    github_data_extensions: list[str] = field(
        default_factory=lambda: [
            ".csv",
            ".tsv",
            ".h5",
            ".hdf5",
            ".parquet",
            ".npz",
            ".npy",
            ".zip",
            ".tar.gz",
            ".json",
            ".jsonl",
            ".feather",
            ".arrow",
            ".mat",
            ".pkl",
            ".nc",
        ]
    )
    github_min_data_file_size_bytes: int = 10_240
    cache_dir: str = "./.cache/external_dataset_locator"
    cache_ttl_days: int = 30
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2000
    enable_github_inspection: bool = True
    enable_impact_factor: bool = True
    debug_mode: bool = False


def validate_config(cfg: LocatorConfig) -> LocatorConfig:
    """
    Check required fields are non-empty, threshold is positive, cache directory is creatable, etc. 
    Fail fast at module entry with a clear error.
    """
    if not cfg.base_url.strip():
        raise ValueError("LocatorConfig.base_url must be non-empty")
    if not cfg.llm_model.strip():
        raise ValueError("LocatorConfig.llm_model must be non-empty")
    if cfg.max_context_chars <= 0:
        raise ValueError("LocatorConfig.max_context_chars must be positive")
    if cfg.http_timeout_seconds <= 0:
        raise ValueError("LocatorConfig.http_timeout_seconds must be positive")
    if cfg.http_max_retries < 0:
        raise ValueError("LocatorConfig.http_max_retries cannot be negative")
    if cfg.openalex_high_impact_threshold <= 0:
        raise ValueError("LocatorConfig.openalex_high_impact_threshold must be positive")
    if cfg.github_min_data_file_size_bytes < 0:
        raise ValueError("LocatorConfig.github_min_data_file_size_bytes cannot be negative")
    if cfg.cache_ttl_days <= 0:
        raise ValueError("LocatorConfig.cache_ttl_days must be positive")
    if not (0.0 <= cfg.llm_temperature <= 2.0):
        raise ValueError("LocatorConfig.llm_temperature must be between 0 and 2")
    if cfg.llm_max_tokens <= 0:
        raise ValueError("LocatorConfig.llm_max_tokens must be positive")

    cache_path = Path(cfg.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    normalized_exts: list[str] = []
    for ext in cfg.github_data_extensions:
        if not ext:
            continue
        ext_norm = ext.lower().strip()
        if not ext_norm.startswith("."):
            ext_norm = f".{ext_norm}"
        normalized_exts.append(ext_norm)
    cfg.github_data_extensions = sorted(set(normalized_exts))

    return cfg
