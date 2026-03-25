from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    project_root: Path
    runtime_dir: Path
    metadata_dir: Path
    queues_dir: Path
    routes_dir: Path
    ledger_dir: Path
    api_dir: Path


def ensure_runtime_paths(project_root: str | Path) -> RuntimePaths:
    root = Path(project_root).resolve()
    runtime_dir = root / "runtime"
    metadata_dir = runtime_dir / "metadata"
    queues_dir = runtime_dir / "queues"
    routes_dir = runtime_dir / "routes"
    ledger_dir = runtime_dir / "ledger"
    api_dir = runtime_dir / "api"
    for path in [runtime_dir, metadata_dir, queues_dir, routes_dir, ledger_dir, api_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return RuntimePaths(
        project_root=root,
        runtime_dir=runtime_dir,
        metadata_dir=metadata_dir,
        queues_dir=queues_dir,
        routes_dir=routes_dir,
        ledger_dir=ledger_dir,
        api_dir=api_dir,
    )
