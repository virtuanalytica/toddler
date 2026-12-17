"""Host paths come from toddler/paths.py only (#91)."""

import os
from pathlib import Path

from toddler import paths

VARIABLES = ("TODDLER_GENERATIONS_ROOT", "TODDLER_STATE_ROOT", "TODDLER_NUMERAI_ROOT",
             "TODDLER_G3_REPLICATION_ROOT", "TODDLER_STORAGE_MOUNTS")


def test_defaults_stay_inside_the_checkout(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for root in (paths.state_root(), paths.numerai_root(), paths.g3_replication_root()):
        assert root.is_relative_to(paths.REPO / ".local")
    assert paths.generations_root() == Path.home() / ".local/share/toddler/generations"
    assert paths.storage_mounts() == ()


def test_variables_reproduce_the_host_layout(monkeypatch, tmp_path):
    state, numerai = tmp_path / "state", tmp_path / "projects" / "numerai-signals"
    monkeypatch.setenv("TODDLER_STATE_ROOT", str(state))
    monkeypatch.setenv("TODDLER_NUMERAI_ROOT", str(numerai))
    monkeypatch.setenv("TODDLER_GENERATIONS_ROOT", str(tmp_path / "generations"))
    monkeypatch.setenv("TODDLER_G3_REPLICATION_ROOT", str(tmp_path / "replication"))
    monkeypatch.setenv("TODDLER_STORAGE_MOUNTS", os.pathsep.join(("/mnt/a", "/mnt/b")))
    assert paths.finance_runs() == state / "finance-agent-runs"
    assert paths.finance_official() == state / "finance-agent-data" / "official"
    assert paths.capability_atlas_state() == state / "knowledge" / "capability-atlas"
    assert paths.numerai_data() == numerai / "data"
    assert paths.yiedl_aggregate() == numerai / "proofs" / "cross_pollination" / "yiedl_agg.parquet"
    assert paths.generations_root() == tmp_path / "generations"
    assert paths.g3_replication_root() == tmp_path / "replication"
    assert paths.storage_mounts() == (Path("/mnt/a"), Path("/mnt/b"))
