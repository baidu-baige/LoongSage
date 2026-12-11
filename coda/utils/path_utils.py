"""Filesystem-path helpers shared across Coda."""

from pathlib import Path

from hydra.core.hydra_config import HydraConfig

# coda/utils/path_utils.py -> parents[2] is the repo root that holds conf/.
CONF_DIR = Path(__file__).resolve().parents[2] / "conf"


def _primary_config_dir() -> Path | None:
    if not HydraConfig.initialized():
        return None

    hydra_config = HydraConfig.get()
    for source in hydra_config.runtime.config_sources:
        if source.provider == "main" and source.schema == "file":
            config_name = hydra_config.job.get("config_name") or ""
            return Path(source.path) / Path(config_name).parent
    return None


def resolve_conf_path(path: str | Path | None) -> str | None:
    """Resolve a relative path against conf/, the primary config dir, then the repo root.

    Absolute paths pass through. Missing relative paths retain the conf/ location
    so callers report the original path in file-open errors.
    """
    if not path:
        return None

    path = Path(path)
    if path.is_absolute():
        return str(path)

    conf_path = CONF_DIR / path
    if conf_path.exists():
        return str(conf_path.resolve())

    primary_dir = _primary_config_dir()
    if primary_dir is not None:
        primary_path = primary_dir / path
        if primary_path.exists():
            return str(primary_path.resolve())

    root_path = CONF_DIR.parent / path
    return str((root_path if root_path.exists() else conf_path).resolve())
