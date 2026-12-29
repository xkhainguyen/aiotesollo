from __future__ import annotations

import pytest

from aiotesollo import config, hand


def test_config_roundtrip(tmp_path, monkeypatch):
    cfg_file = tmp_path / "aiotesollo.json"
    monkeypatch.setenv("AIOTESOLLO_CONFIG", str(cfg_file))

    assert config.get_last_connection() == {}
    config.save_last_connection("169.254.186.72", port=502, interface="enx001122")
    assert config.get_last_connection() == {
        "ip": "169.254.186.72",
        "port": 502,
        "interface": "enx001122",
    }


def test_parse_joint_and_limits():
    assert hand.parse_joint("F1J1") == 0
    assert hand.parse_joint("f2 j3") == 6
    assert hand.parse_joint("12") == 11
    with pytest.raises(ValueError):
        hand.parse_joint("F4J1")
    with pytest.raises(ValueError):
        hand.parse_joint("F1J5")

    assert hand.outside_limits(hand.DEFAULT_HOME_QPOS) == []
    bad = hand.DEFAULT_HOME_QPOS.copy()
    bad[2] = -0.5  # F1J3 lower limit is 0 deg
    assert hand.outside_limits(bad) == [2]
