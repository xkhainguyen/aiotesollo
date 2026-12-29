from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from aiotesollo.hand import DEFAULT_HOME_QPOS, DOF
from aiotesollo.sim import TesolloSim, duty_to_torque


def test_duty_to_torque_sign_and_back_emf():
    tau_pos = duty_to_torque(10.0, 0.0)
    assert tau_pos > 0.0
    tau_moving = duty_to_torque(10.0, 0.5)
    assert tau_moving < tau_pos


def test_sim_tracks_pd_target():
    sim = TesolloSim(kp=80.0, kd=3.0, max_duty=20.0, control_hz=200.0)
    q0 = DEFAULT_HOME_QPOS.copy()
    sim.reset(q0)
    target = q0.copy()
    target[2] += 0.25
    target[6] += 0.25

    for _ in range(150):  # 0.75 s
        sim.step(target)

    assert abs(sim.q[2] - target[2]) < 0.05
    assert abs(sim.q[6] - target[6]) < 0.05


def test_sim_lag_steps():
    sim = TesolloSim(control_hz=200.0, lag_steps=2)
    sim.reset(DEFAULT_HOME_QPOS)
    q_before = sim.q.copy()
    cmd = np.zeros(DOF)
    cmd[2] = 15.0
    sim.step_duty(cmd)
    # 5 physics steps per 200 Hz control tick, with 2 steps of lag -> torque applies for 3 steps.
    assert sim.q[2] != q_before[2]
