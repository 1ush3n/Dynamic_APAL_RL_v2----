from __future__ import annotations

from pathlib import Path

import pytest

from apal_config import Config, load_config_files
from apal_config.paths import resolve_checkpoint_paths, resolve_workspace_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_initial_schedule_config_loads_from_yaml() -> None:
    cfg = load_config_files([str(PROJECT_ROOT / "conf" / "experiment" / "initial_schedule.yaml")])

    assert isinstance(cfg, Config)
    assert cfg.experiment_name == "initial_schedule"
    assert cfg.enable_dynamic_events is False
    assert cfg.enable_station_breakdown is False
    assert cfg.enable_material_delay is False
    assert cfg.randomize_durations is True


def test_reschedule_config_loads_from_yaml() -> None:
    cfg = load_config_files([str(PROJECT_ROOT / "conf" / "experiment" / "reschedule_task_delay.yaml")])

    assert cfg.experiment_name == "reschedule_task_delay"
    assert cfg.enable_reschedule_mode is True
    assert cfg.enable_dynamic_events is False
    assert cfg.reschedule_eval_num_scenarios >= 1


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("experiment:\n  does_not_exist: 1\n", encoding="utf-8")

    with pytest.raises(KeyError):
        load_config_files([str(bad_config)])


def test_config_paths_are_resolved_cross_platform() -> None:
    cfg = Config()
    cfg.experiment_name = "initial_schedule"
    paths = resolve_checkpoint_paths(cfg, PROJECT_ROOT)

    assert paths["checkpoint_path"] == PROJECT_ROOT / "checkpoints" / "initial_schedule" / "latest_checkpoint.pth"
    assert resolve_workspace_path("data/283.csv", PROJECT_ROOT) == PROJECT_ROOT / "data" / "283.csv"
