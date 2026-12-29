from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from aiotesollo import DEFAULT_HOME_QPOS, DOF, TesolloController
from aiotesollo.transport import HandInfo, HandSample, Layout


class FakeTransport:
    name = "fake"

    def __init__(self, q0=None) -> None:
        self.q = DEFAULT_HOME_QPOS.copy() if q0 is None else np.asarray(q0, dtype=float).copy()
        self.qd = np.zeros(DOF, dtype=float)
        self.current_mA = np.zeros(DOF, dtype=float)
        self.temp_C = np.full(DOF, 32.0, dtype=float)
        self.ft = np.zeros((3, 6), dtype=float)
        self.error = 0
        self.sent_duties: list[np.ndarray] = []
        self.zero_ft_calls = 0
        self.closed = False
        self.info = HandInfo(product_id=0x3F02, firmware=(3, 0), sensor_code=0x01, sensor_byte=0x07)
        self.layout = Layout(self.info, read_sensor=True)

    def connect(self):
        return self.info, self.layout

    def read(self) -> HandSample:
        return HandSample(
            qpos=self.q.copy(),
            raw_vel=np.zeros(DOF, dtype=float),
            current_mA=self.current_mA.copy(),
            temp_C=self.temp_C.copy(),
            ft=self.ft.copy(),
            error=self.error,
            host_ns=time.perf_counter_ns(),
        )

    def send_duty(self, duty_percent: np.ndarray) -> None:
        u = np.asarray(duty_percent, dtype=float).copy()
        self.sent_duties.append(u)
        # First-order kinematic integration (~2.5 rad/s at 10% duty) so move tests converge.
        self.qd = 0.25 * u
        self.q = self.q + self.qd * 0.005

    def zero_ft(self) -> None:
        self.zero_ft_calls += 1
        self.ft[:] = 0.0

    def close(self) -> None:
        self.closed = True


def test_impedance_duty_move_recording_and_zero_on_stop():
    async def _run():
        tr = FakeTransport()
        ctrl = TesolloController(tr, rate_hz=200.0, kp=40.0, kd=1.0, max_duty=15.0, realtime_priority=False)
        await ctrl.start()
        try:
            assert ctrl.state is not None
            assert ctrl.dof == 12
            ctrl.start_recording(seconds=5.0)

            goal = ctrl.initial_qpos.copy()
            goal[6] += 0.15
            await ctrl.move(goal, max_velocity=2.0, max_acceleration=10.0, max_jerk=80.0)
            await ctrl.wait(0.05)
            assert abs(ctrl.state["qpos"][6] - goal[6]) < 0.03

            ctrl.switch("duty")
            ctrl.set_freq(100)
            cmd = np.zeros(DOF)
            cmd[2] = 5.0
            await ctrl.set("duty", cmd)
            await ctrl.wait(0.02)
            assert any(abs(d[2] - 5.0) < 1e-6 for d in tr.sent_duties)

            await ctrl.zero_ft()
            assert tr.zero_ft_calls == 1

            rec = ctrl.stop_recording()
            assert len(rec["tick_ns"]) > 10
            assert rec["q"].shape[1] == DOF
        finally:
            await ctrl.stop()

        # Final 3 commands sent on shutdown must be strictly zero.
        assert len(tr.sent_duties) >= 3
        for last in tr.sent_duties[-3:]:
            assert np.allclose(last, 0.0)

    asyncio.run(_run())


def test_safety_stops_temp_and_force():
    async def _run_temp():
        tr = FakeTransport()
        ctrl = TesolloController(tr, rate_hz=200.0, max_temp=50.0, realtime_priority=False)
        await ctrl.start()
        try:
            tr.temp_C[0] = 52.0
            with pytest.raises(RuntimeError, match="52.0 C"):
                await ctrl.wait(0.2)
        finally:
            await ctrl.stop()
        assert np.allclose(tr.sent_duties[-1], 0.0)

    async def _run_force():
        tr = FakeTransport()
        tr.ft[:, 2] = -9.5  # un-tared unloaded F/T offset must not trip startup
        ctrl = TesolloController(tr, rate_hz=200.0, max_force_N=1.0, realtime_priority=False)
        await ctrl.start()
        try:
            tr.ft[1, 2] = -8.0  # +1.5 N delta from baseline
            with pytest.raises(RuntimeError, match="max_force_N"):
                await ctrl.wait(0.2)
        finally:
            await ctrl.stop()
        assert np.allclose(tr.sent_duties[-1], 0.0)

    asyncio.run(_run_temp())
    asyncio.run(_run_force())


def test_dry_run_sends_nothing():
    async def _run():
        tr = FakeTransport()
        ctrl = TesolloController(tr, rate_hz=100.0, dry_run=True, realtime_priority=False)
        await ctrl.start()
        try:
            await ctrl.wait(0.05)
            assert ctrl.stats["ticks"] > 0
            assert ctrl.stats["sends"] == 0
            assert tr.sent_duties == []
        finally:
            await ctrl.stop()
        assert tr.sent_duties == []

    asyncio.run(_run())


def test_mujoco_controller_end_to_end():
    pytest.importorskip("mujoco")

    async def _run():
        ctrl = TesolloController("mujoco", rate_hz=200.0, kp=80.0, kd=3.0, max_duty=20.0, realtime_priority=False)
        await ctrl.start()
        try:
            assert ctrl.transport.name == "mujoco"
            goal = ctrl.initial_qpos.copy()
            goal[6] += 0.20
            await ctrl.move(goal, max_velocity=1.5, max_acceleration=8.0, max_jerk=60.0)
            await ctrl.wait(0.1)
            assert abs(ctrl.state["qpos"][6] - goal[6]) < 0.08
        finally:
            await ctrl.stop()

    asyncio.run(_run())
