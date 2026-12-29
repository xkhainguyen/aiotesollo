"""MuJoCo simulation of the Tesollo DG-3F-M with host-rate PD or direct PWM duty.

Matches `TesolloController` units: joint angles in rad, velocities in rad/s,
control effort in PWM duty percent (-100..100). Motor duty is converted to
joint torque via a quasistatic DC motor model:

    tau = kt * (V * duty / 100 - ke * qd) / R

Requires `mujoco` (`pip install "aiotesollo[sim]"`).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from .hand import DEFAULT_HOME_QPOS, DOF
from .model import DEFAULT_XML, MJCF_JOINTS


def duty_to_torque(
    duty_percent,
    qvel,
    *,
    supply_voltage: float = 24.0,
    resistance_ohm: float = 17.0,
    back_emf: float = 2.4,
    torque_constant: float = 2.4,
) -> np.ndarray:
    """Quasistatic DC motor equation mapping PWM duty (%) and joint velocity (rad/s) to torque (N*m)."""
    u = np.asarray(duty_percent, dtype=float)
    qd = np.asarray(qvel, dtype=float)
    return torque_constant * (supply_voltage * (u / 100.0) - back_emf * qd) / resistance_ohm


class TesolloSim:
    """Simulated DG-3F-M hand stepping MuJoCo physics under host-rate duty or PD commands."""

    def __init__(
        self,
        xml_path: str | Path | None = None,
        *,
        kp=60.0,
        kd=3.0,
        max_duty: float = 15.0,
        control_hz: float = 200.0,
        supply_voltage: float = 24.0,
        resistance_ohm: float = 17.0,
        back_emf: float = 2.4,
        torque_constant: float = 2.4,
        lag_steps: int = 0,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        path = DEFAULT_XML if xml_path is None else Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        if self.model.nu != DOF:
            raise ValueError(f"expected {DOF} actuators, got {self.model.nu}")

        steps = 1.0 / (float(control_hz) * self.model.opt.timestep)
        self.decimation = int(round(steps))
        if abs(steps - self.decimation) > 1e-6 or self.decimation < 1:
            raise ValueError(f"control_hz {control_hz} is not an integer divisor of 1/timestep")
        if lag_steps < 0:
            raise ValueError("lag_steps must be nonnegative")

        self.lag_steps = int(lag_steps)
        self._qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in MJCF_JOINTS])
        self._dadr = np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in MJCF_JOINTS])
        self.kp = np.broadcast_to(np.asarray(kp, dtype=float), (DOF,)).copy()
        self.kd = np.broadcast_to(np.asarray(kd, dtype=float), (DOF,)).copy()
        self.max_duty = float(max_duty)
        self.supply_voltage = float(supply_voltage)
        self.resistance_ohm = float(resistance_ohm)
        self.back_emf = float(back_emf)
        self.torque_constant = float(torque_constant)
        self.duty = np.zeros(DOF, dtype=float)
        self.reset()

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self._qadr].copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel[self._dadr].copy()

    def reset(self, qpos=None) -> None:
        """Reset joint angles (default DEFAULT_HOME_QPOS) at rest."""
        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._qadr] = DEFAULT_HOME_QPOS if qpos is None else np.asarray(qpos, dtype=float)
        self._mujoco.mj_forward(self.model, self.data)
        self.duty = np.zeros(DOF, dtype=float)
        self._applied_duty = np.zeros(DOF, dtype=float)
        self._pending: deque[tuple[int, np.ndarray]] = deque()
        self._steps = 0

    def step_duty(self, duty_percent) -> None:
        """Apply a zero-order-held PWM duty (%) command for one control period."""
        cmd = np.clip(np.asarray(duty_percent, dtype=float), -100.0, 100.0)
        self._pending.append((self._steps + self.lag_steps, cmd))
        for _ in range(self.decimation):
            while self._pending and self._pending[0][0] <= self._steps:
                self._applied_duty = self._pending.popleft()[1]
            self.duty = self._applied_duty.copy()
            tau = duty_to_torque(
                self.duty,
                self.data.qvel[self._dadr],
                supply_voltage=self.supply_voltage,
                resistance_ohm=self.resistance_ohm,
                back_emf=self.back_emf,
                torque_constant=self.torque_constant,
            )
            self.data.ctrl[:] = np.clip(tau, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
            self._mujoco.mj_step(self.model, self.data)
            self._steps += 1

    def step(self, q_desired, qd_desired=None, duty_ff=None) -> None:
        """Compute one host-rate PD duty command and advance one control period."""
        q_des = np.asarray(q_desired, dtype=float)
        qd_des = np.zeros(DOF, dtype=float) if qd_desired is None else np.asarray(qd_desired, dtype=float)
        ff = np.zeros(DOF, dtype=float) if duty_ff is None else np.asarray(duty_ff, dtype=float)
        duty = np.clip(self.kp * (q_des - self.q) + self.kd * (qd_des - self.qd) + ff, -self.max_duty, self.max_duty)
        self.step_duty(duty)
