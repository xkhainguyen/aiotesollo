from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from aiotesollo.hand import DEFAULT_HOME_QPOS, FINGERS, JOINT_LIMITS
from aiotesollo.model import HandModel


def test_hand_model_fk_and_clearance():
    model = HandModel()
    assert all(len(model.geoms[part]) > 0 for part in (*FINGERS, "palm"))

    tips_home = model.tip_positions(DEFAULT_HOME_QPOS)
    assert tips_home.shape == (3, 3)
    assert np.all(np.isfinite(tips_home))

    q_moved = DEFAULT_HOME_QPOS.copy()
    q_moved[6] += 0.3
    tips_moved = model.tip_positions(q_moved)
    assert np.linalg.norm(tips_moved[1] - tips_home[1]) > 0.01

    clearance = model.clearance("F2", DEFAULT_HOME_QPOS, margin=0.005)
    assert clearance.slack(DEFAULT_HOME_QPOS) >= 0.0


def test_solve_finger_ik_reaches_reachable_target_within_limits():
    model = HandModel()
    q_goal = DEFAULT_HOME_QPOS.copy()
    q_goal[6] += 0.25
    q_goal[7] += 0.20
    target_tip = model.tip_positions(q_goal)[1]

    margin = 0.09
    q_solved = model.solve_finger_ik(1, target_tip, DEFAULT_HOME_QPOS, margin_rad=margin)
    achieved = model.tip_positions(q_solved)[1]
    assert np.linalg.norm(achieved - target_tip) < 2e-3
    assert np.all(q_solved[4:8] >= JOINT_LIMITS[4:8, 0] + margin - 1e-9)
    assert np.all(q_solved[4:8] <= JOINT_LIMITS[4:8, 1] - margin + 1e-9)
    # Other fingers are untouched.
    assert np.allclose(q_solved[:4], DEFAULT_HOME_QPOS[:4])
    assert np.allclose(q_solved[8:], DEFAULT_HOME_QPOS[8:])
