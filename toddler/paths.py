"""Host data locations: the one configuration point for paths outside Git (issue #91).

Registries, market data and runtime state live outside the repository. Code never hard-codes
host paths; every root below is an environment variable with a default inside the git-ignored
`.local/` directory of this checkout (the generation registry keeps its existing per-user
default). Setting a variable to the old host path reproduces the old behaviour exactly.

  TODDLER_GENERATIONS_ROOT     generation registry and lineage ledger
  TODDLER_STATE_ROOT           runtime state: finance-agent-runs/, finance-agent-data/official/,
                               knowledge/capability-atlas/ (pipeline, graphs, LightRAG pilot)
  TODDLER_NUMERAI_ROOT         Numerai Signals project: data/ and proofs/ (YIEDL aggregate)
  TODDLER_G3_REPLICATION_ROOT  frozen G3-recombined replication registry
  TODDLER_STORAGE_MOUNTS       os.pathsep-separated mounts for the storage budget (default none)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOCAL = REPO / ".local"


def _env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


def generations_root() -> Path:
    return _env("TODDLER_GENERATIONS_ROOT", Path.home() / ".local/share/toddler/generations")


def state_root() -> Path:
    return _env("TODDLER_STATE_ROOT", LOCAL / "state")


def numerai_root() -> Path:
    return _env("TODDLER_NUMERAI_ROOT", LOCAL / "numerai-signals")


def g3_replication_root() -> Path:
    return _env("TODDLER_G3_REPLICATION_ROOT",
                LOCAL / "toddler-g3-recombined-replication-20261008" / "registry")


def storage_mounts() -> tuple[Path, ...]:
    return tuple(Path(p) for p in os.environ.get("TODDLER_STORAGE_MOUNTS", "").split(os.pathsep) if p)


def finance_runs() -> Path:
    return state_root() / "finance-agent-runs"


def finance_official() -> Path:
    return state_root() / "finance-agent-data" / "official"


def capability_atlas_state() -> Path:
    return state_root() / "knowledge" / "capability-atlas"


def numerai_data() -> Path:
    return numerai_root() / "data"


def yiedl_aggregate() -> Path:
    return numerai_root() / "proofs" / "cross_pollination" / "yiedl_agg.parquet"
