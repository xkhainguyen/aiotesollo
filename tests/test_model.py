from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from aiotesollo.hand import DEFAULT_HOME_QPOS, FINGERS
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
