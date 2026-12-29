"""Asyncio joint controller for Tesollo DG-3F-M hands over Developer Mode TCP."""
from __future__ import annotations

import asyncio
import atexit
from collections import deque
import ctypes
import os
import sys
import threading
import time

import numpy as np

from .config import get_last_connection, save_last_connection
from .hand import (
    DEFAULT_HOME_QPOS,
    DEFAULT_IP,
    DEFAULT_PORT,
    DOF,
    JOINT_LIMITS,
    JOINT_NAMES,
    is_mujoco_target,
    outside_limits,
)
from .transport import (
    HandSample,
    HandTransport,
    MujocoTransport,
    TcpTransport,
    describe,
)

# Hard upper bound on PWM duty (%) allowed by TesolloController.
MAX_DUTY_CAP = 30.0
SWITCH_INTERVAL_S = 0.0005
_TARGETS = ("q_desired", "qd_desired", "duty_ff", "duty")


class _TimeConstraint(ctypes.Structure):
    """Mach thread_time_constraint_policy_data_t; times in mach absolute units."""

    _fields_ = [
        ("period", ctypes.c_uint32),
        ("computation", ctypes.c_uint32),
        ("constraint", ctypes.c_uint32),
        ("preemptible", ctypes.c_int),
    ]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


def _mach_realtime(libc, period_s: float) -> bool:
    timebase = _Timebase()
    libc.mach_timebase_info(ctypes.byref(timebase))
    ticks = lambda seconds: int(seconds * 1e9 * timebase.denom / timebase.numer)
    policy = _TimeConstraint(ticks(period_s), ticks(0.5 * period_s), ticks(0.9 * period_s), 1)
    libc.pthread_self.restype = ctypes.c_void_p
    libc.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
    libc.pthread_mach_thread_np.restype = ctypes.c_uint32
    libc.thread_policy_set.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    thread_time_constraint_policy, count = 2, 4
    thread = libc.pthread_mach_thread_np(libc.pthread_self())
    return libc.thread_policy_set(thread, thread_time_constraint_policy, ctypes.byref(policy), count) == 0


def _prioritize_current_thread(period_s: float) -> str:
    """Apply best available real-time scheduling for the control thread."""
    applied = "default"
    if sys.platform == "darwin":
        qos_user_interactive = 0x21
        libc = ctypes.CDLL(None)
        if libc.pthread_set_qos_class_self_np(qos_user_interactive, 0) == 0:
            applied = "qos_user_interactive"
        if _mach_realtime(libc, period_s):
            applied = "mach_realtime"
    elif sys.platform.startswith("linux"):
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
            applied = "sched_fifo_80"
        except (PermissionError, OSError):
            pass
    return applied


class _VelocityEstimator:
    """Causal windowed finite-difference joint velocity estimator (rad/s)."""

    def __init__(self, window_s: float = 0.03, dof: int = DOF) -> None:
        self.window_ns = int(round(window_s * 1e9))
        self.dof = int(dof)
        self._history: deque[tuple[int, np.ndarray]] = deque()

    def reset(self) -> None:
        self._history.clear()

    def update(self, host_ns: int, qpos: np.ndarray) -> np.ndarray:
        self._history.append((host_ns, qpos.copy()))
        while len(self._history) > 2 and self._history[1][0] < host_ns - self.window_ns:
            self._history.popleft()
        old_ns, old_q = self._history[0]
        dt = (host_ns - old_ns) * 1e-9
        if dt <= 0.0:
            return np.zeros(self.dof, dtype=float)
        return (qpos - old_q) / dt


class _Recording:
    """Per-tick telemetry and command recording filled by the loop thread."""

    def __init__(self, capacity: int, dof: int, fingers: int) -> None:
        self.n = 0
        self.tick_ns = np.zeros(capacity, np.int64)
        self.scheduled_ns = np.zeros(capacity, np.int64)
        self.io_ns = np.zeros(capacity, np.int64)
        self.q_cmd = np.zeros((capacity, dof), np.float32)
        self.qd_cmd = np.zeros((capacity, dof), np.float32)
        self.duty_cmd = np.zeros((capacity, dof), np.float32)
        self.q = np.zeros((capacity, dof), np.float32)
        self.qd = np.zeros((capacity, dof), np.float32)
        self.current_mA = np.zeros((capacity, dof), np.float32)
        self.temp_C = np.zeros((capacity, dof), np.float32)
        self.ft = np.full((capacity, fingers, 6), np.nan, np.float32)

    def append(self, tick_ns: int, scheduled_ns: int, io_ns: int, q_cmd, qd_cmd, duty_cmd, state: dict) -> None:
        i = self.n
        if i == len(self.tick_ns):
            return
        self.tick_ns[i] = tick_ns
        self.scheduled_ns[i] = scheduled_ns
        self.io_ns[i] = io_ns
        self.q_cmd[i] = q_cmd
        self.qd_cmd[i] = qd_cmd
        self.duty_cmd[i] = duty_cmd
        self.q[i] = state["qpos"]
        self.qd[i] = state["qvel"]
        self.current_mA[i] = state["current_mA"]
        self.temp_C[i] = state["temp_C"]
        if state["ft"] is not None:
            self.ft[i] = state["ft"]
        self.n = i + 1

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: value[: self.n] for name, value in vars(self).items() if name != "n"}


def _as_vector(value, size: int, name: str, *, nonnegative: bool = False) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape == ():
        arr = np.full(size, float(arr))
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape {(size,)}, got {arr.shape}")
    if not np.all(np.isfinite(arr)) or (nonnegative and np.any(arr < 0.0)):
        raise ValueError(f"{name} must be finite" + (" and nonnegative" if nonnegative else ""))
    return arr.copy()


class TesolloController:
    """Asyncio joint controller for Tesollo DG-3F-M hands.

    Matches the `aioflexiv` / `aiowuji` / `aiofranka` controller API so arm and
    hand controllers compose in one Python asyncio process.

    Supported modes:
    - `impedance`: host-side PD loop tracks `q_desired` and `qd_desired`:
      `duty = clip(kp * (q_desired - q) + kd * (qd_desired - qd)
                  + friction * tanh(qd_desired / friction_velocity) + duty_ff,
                  -max_duty, max_duty)`
    - `duty`: sends `duty` (% in [-max_duty, max_duty]) directly to each motor

    Angles are in radians (`qpos`, `qvel`), control effort is PWM duty in
    percent (`-100..100`, capped by `max_duty`), `kp` is in `%/rad`, and `kd`
    is in `%*s/rad`.

    Pass `"mujoco"` as `target` to run the same controller against the bundled
    MuJoCo DG-3F-M simulation (`pip install "aiotesollo[sim]"`).
    """

    def __init__(
        self,
        target: str | HandTransport | None = None,
        *,
        port: int | None = None,
        interface: str | None = "auto",
        kp=150.0,
        kd=6.0,
        friction=0.0,
        max_duty: float = 20.0,
        rate_hz: float = 200.0,
        max_temp: float = 55.0,
        max_current_mA: float = 250.0,
        max_motor_current_mA: float = 600.0,
        limit_margin_deg: float = 5.0,
        max_force_N: float | None = None,
        max_tracking_error: float | None = None,
        stale_ms: float = 100.0,
        velocity_window_s: float = 0.03,
        dry_run: bool = False,
        realtime_priority: bool = True,
        read_sensor: bool = True,
        mujoco_initial_qpos: np.ndarray | list[float] | None = None,
        mujoco_xml_path: str | None = None,
        supply_voltage: float = 24.0,
    ) -> None:
        if not (0.0 <= max_duty <= MAX_DUTY_CAP):
            raise ValueError(f"max_duty must be within [0, {MAX_DUTY_CAP}]%")
        if not (20.0 <= rate_hz <= 500.0):
            raise ValueError("rate_hz must be within [20, 500] Hz")
        if max_force_N is not None and max_force_N <= 0.0:
            raise ValueError("max_force_N must be positive")
        if max_tracking_error is not None and max_tracking_error <= 0.0:
            raise ValueError("max_tracking_error must be positive")

        self._target = target
        self._port = port
        self._interface = interface
        self._read_sensor = bool(read_sensor)
        self._mujoco_initial_qpos = mujoco_initial_qpos
        self._mujoco_xml_path = mujoco_xml_path
        self._supply_voltage = float(supply_voltage)

        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._dof = DOF
        self._kp = _as_vector(kp, self._dof, "kp", nonnegative=True)
        self._kd = _as_vector(kd, self._dof, "kd", nonnegative=True)
        self.max_duty = float(max_duty)
        self.friction = friction
        self.friction_velocity = 0.05  # rad/s scale for tanh friction feedforward
        self.rate_hz = float(rate_hz)
        self.max_temp = float(max_temp)
        self.max_current_mA = float(max_current_mA)
        self.max_motor_current_mA = float(max_motor_current_mA)
        self.limit_margin_rad = float(np.deg2rad(limit_margin_deg))
        self.max_force_N = None if max_force_N is None else float(max_force_N)
        self.max_tracking_error = None if max_tracking_error is None else float(max_tracking_error)
        self.stale_ms = float(stale_ms)
        self.dry_run = bool(dry_run)
        self.realtime_priority = bool(realtime_priority)
        self.thread_priority: str | None = None

        self.transport: HandTransport | None = None
        self.info = None
        self.layout = None
        self.device_description: str | None = None

        self.state: dict | None = None
        self.initial_qpos: np.ndarray | None = None
        self.q_desired: np.ndarray | None = None
        self.qd_desired: np.ndarray | None = None
        self.duty_ff: np.ndarray | None = None
        self.duty: np.ndarray | None = None
        self.error: str | None = None
        self.warnings: set[str] = set()
        self.stats = {
            "ticks": 0,
            "sends": 0,
            "overruns": 0,
            "max_interval_ms": 0.0,
            "max_tracking_error": 0.0,
        }

        self._mode = "impedance"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._motion = None  # (start_ns, ruckig trajectory, goal, done event)
        self._recording: _Recording | None = None
        self._vel = _VelocityEstimator(window_s=velocity_window_s, dof=self._dof)
        self._recent_duty: deque[np.ndarray] = deque(maxlen=8)
        self._ft_baseline: np.ndarray | None = None
        self._ft_grace_until_ns: int = 0
        self._ft_rebaseline_samples: list[np.ndarray] = []
        self._switch_interval: float | None = None
        self._started = False
        self._shut_down = False
        self._owns_transport = False
        self._atexit_registered = False
        self._update_freq = 50.0
        self._last_update_time: dict[str, float] = {}

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def kp(self) -> np.ndarray:
        return self._kp.copy()

    @kp.setter
    def kp(self, value) -> None:
        self.set_gains(kp=value)

    @property
    def kd(self) -> np.ndarray:
        return self._kd.copy()

    @kd.setter
    def kd(self, value) -> None:
        self.set_gains(kd=value)

    def set_gains(self, kp=None, kd=None) -> None:
        """Update host PD gains atomically (kp in %/rad, kd in %*s/rad)."""
        new_kp = self._kp if kp is None else _as_vector(kp, self._dof, "kp", nonnegative=True)
        new_kd = self._kd if kd is None else _as_vector(kd, self._dof, "kd", nonnegative=True)
        with self._lock:
            self._kp, self._kd = new_kp, new_kd

    @property
    def friction(self) -> np.ndarray:
        """Per-joint Coulomb friction feedforward (%) for impedance mode."""
        return self._friction.copy()

    @friction.setter
    def friction(self, value) -> None:
        arr = _as_vector(value, self._dof, "friction", nonnegative=True)
        if np.any(arr > self.max_duty):
            raise ValueError(f"friction exceeds max_duty {self.max_duty}%")
        with self._lock:
            self._friction = arr

    # ---- lifecycle -------------------------------------------------------

    async def start(self) -> None:
        """Connect to the hand, verify initial telemetry, and launch the control thread."""
        if self._started and not self._shut_down:
            raise RuntimeError("controller is already running")
        self._shut_down = False
        self._stop.clear()
        self.error = None
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch_interval, SWITCH_INTERVAL_S))
        try:
            await asyncio.to_thread(self._prepare)
            self._started = True
            if not self._atexit_registered:
                atexit.register(self._emergency_zero_atexit)
                self._atexit_registered = True
            self._thread = threading.Thread(target=self._run, name="aiotesollo-loop", daemon=True)
            self._thread.start()
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Stop the control thread, zero every motor 3 times, and close the connection."""
        await asyncio.to_thread(self._shutdown)

    def _build_transport(self) -> tuple[HandTransport, bool]:
        if self._target is not None and not isinstance(self._target, str):
            return self._target, False

        if is_mujoco_target(self._target):
            return (
                MujocoTransport(
                    rate_hz=self.rate_hz,
                    initial_qpos=self._mujoco_initial_qpos,
                    xml_path=self._mujoco_xml_path,
                    supply_voltage=self._supply_voltage,
                ),
                True,
            )

        saved = get_last_connection()
        ip = self._target.strip() if isinstance(self._target, str) and self._target.strip() else saved.get("ip", DEFAULT_IP)
        port = self._port if self._port is not None else saved.get("port", DEFAULT_PORT)
        interface = self._interface
        if interface == "auto" and "interface" in saved and not os.environ.get("AIOTESOLLO_INTERFACE"):
            interface = saved["interface"]
        timeout_s = max(0.05, self.stale_ms * 1e-3)
        return (
            TcpTransport(
                ip=ip,
                port=port,
                interface=interface,
                timeout=timeout_s,
                read_only=self.dry_run,
                read_sensor=self._read_sensor,
            ),
            True,
        )

    def _prepare(self) -> None:
        self.transport, self._owns_transport = self._build_transport()
        self.info, self.layout = self.transport.connect()
        self.device_description = describe(self.info, self.layout)
        if self.layout.motors != DOF:
            raise RuntimeError(
                f"aiotesollo v0.1 limits target DG-3F-M ({DOF} DOF); connected {self.layout.name} ({self.layout.motors} motors)"
            )

        if isinstance(self.transport, TcpTransport):
            try:
                save_last_connection(
                    self.transport.ip,
                    port=self.transport.port,
                    interface=self.transport.bound_interface or self.transport.interface,
                )
            except Exception:
                pass

        if not self.dry_run:
            self._send_zero(repeat=1)

        samples = [self.transport.read() for _ in range(5)]
        sample = samples[-1]
        ft_frames = [s.ft for s in samples if s.ft is not None]
        self._ft_baseline = np.median(np.stack(ft_frames, axis=0), axis=0) if ft_frames else None
        self._check_sample(sample, driven=())
        if outside_limits(sample.qpos):
            bad = [JOINT_NAMES[i] for i in outside_limits(sample.qpos)]
            raise RuntimeError(f"refusing to start: joints outside hardware limits: {bad}")

        self._vel.reset()
        qvel = self._vel.update(sample.host_ns, sample.qpos)
        self._set_state(sample, qvel, np.zeros(self._dof, dtype=float))
        self.initial_qpos = sample.qpos.copy()
        self.q_desired = self.initial_qpos.copy()
        self.qd_desired = np.zeros(self._dof, dtype=float)
        self.duty_ff = np.zeros(self._dof, dtype=float)
        self.duty = np.zeros(self._dof, dtype=float)

    def _send_zero(self, *, repeat: int = 1) -> None:
        if self.transport is None or self.dry_run:
            return
        zeros = np.zeros(self._dof, dtype=float)
        with self._io_lock:
            for _ in range(repeat):
                self.transport.send_duty(zeros)
        self._recent_duty.append(zeros)

    def _emergency_zero_atexit(self) -> None:
        if not self._shut_down and self._started:
            try:
                self._shutdown()
            except Exception:
                pass

    def _shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._switch_interval is not None:
            sys.setswitchinterval(self._switch_interval)
            self._switch_interval = None

        problems: list[str] = []
        if self.transport is not None:
            if not self.dry_run:
                try:
                    self._send_zero(repeat=3)
                except Exception as exc:
                    problems.append(f"zeroing duty failed: {exc}")
            if self._owns_transport:
                try:
                    self.transport.close()
                except Exception as exc:
                    problems.append(f"closing transport failed: {exc}")
        if self._atexit_registered:
            atexit.unregister(self._emergency_zero_atexit)
            self._atexit_registered = False
        self._started = False
        if problems and self.error is None:
            self.error = "; ".join(problems)

    # ---- commands --------------------------------------------------------

    def switch(self, controller_type: str) -> None:
        """Switch between 'impedance' (host PD) and 'duty' (direct PWM %) modes."""
        if controller_type not in ("impedance", "duty"):
            raise ValueError(f"Unknown controller type: {controller_type!r} (expected 'impedance' or 'duty')")
        if self.state is None:
            self._mode = controller_type
            return
        self._raise_if_stopped()
        q = self.state["qpos"].copy()
        with self._lock:
            self._cancel_motion()
            self.q_desired = q
            self.qd_desired = np.zeros(self._dof, dtype=float)
            self.duty_ff = np.zeros(self._dof, dtype=float)
            self.duty = np.zeros(self._dof, dtype=float)
            self._mode = controller_type
        self._last_update_time.clear()

    def set_freq(self, freq: float) -> None:
        """Set the pacing rate (Hz) used by `await controller.set(...)`."""
        if freq <= 0.0:
            raise ValueError("freq must be positive")
        self._update_freq = float(freq)

    async def set(self, attr: str, value) -> None:
        """Set a target (`q_desired`, `qd_desired`, `duty_ff`, or `duty`), paced to `set_freq()` Hz."""
        now = time.perf_counter()
        target_time = self._last_update_time.get(attr, now) + 1.0 / self._update_freq
        self.set_now(attr, value)
        self._last_update_time[attr] = max(target_time, now)
        if target_time > now:
            await asyncio.sleep(target_time - now)

    def set_now(self, attr: str, value) -> None:
        """Update a target immediately without sleeping (useful in multi-device loops)."""
        if self.state is None:
            raise RuntimeError("Call await controller.start() first")
        self._raise_if_stopped()
        if attr not in _TARGETS:
            raise ValueError(f"attr must be one of {_TARGETS}")
        arr = _as_vector(value, self._dof, attr)
        if attr == "q_desired" and outside_limits(arr):
            bad = [JOINT_NAMES[i] for i in outside_limits(arr)]
            raise ValueError(f"q_desired joints outside hardware limits: {bad}")
        if attr in ("duty_ff", "duty") and np.any(np.abs(arr) > self.max_duty):
            raise ValueError(f"{attr} exceeds max_duty {self.max_duty}%")
        with self._lock:
            if attr != "duty":
                self._cancel_motion()
            setattr(self, attr, arr)

    async def move(
        self,
        qpos=None,
        *,
        max_velocity=1.0,
        max_acceleration=4.0,
        max_jerk=40.0,
    ) -> None:
        """Move smoothly to a joint target (rad) with Ruckig (default: DEFAULT_HOME_QPOS)."""
        if self.state is None:
            raise RuntimeError("Call await controller.start() before move()")
        self._raise_if_stopped()
        from ruckig import InputParameter, Result, Ruckig, Trajectory

        if self._mode != "impedance":
            self.switch("impedance")
        goal = DEFAULT_HOME_QPOS.copy() if qpos is None else _as_vector(qpos, self._dof, "qpos")
        if outside_limits(goal, margin=self.limit_margin_rad):
            bad = [JOINT_NAMES[i] for i in outside_limits(goal, margin=self.limit_margin_rad)]
            raise ValueError(f"qpos joints within limit margin: {bad}")

        with self._lock:
            start = self.q_desired.copy()
            start_vel = self.qd_desired.copy()

        inp = InputParameter(self._dof)
        inp.current_position = start.tolist()
        inp.current_velocity = start_vel.tolist()
        inp.current_acceleration = [0.0] * self._dof
        inp.target_position = goal.tolist()
        inp.target_velocity = [0.0] * self._dof
        inp.target_acceleration = [0.0] * self._dof
        inp.max_velocity = _as_vector(max_velocity, self._dof, "max_velocity", nonnegative=True).tolist()
        inp.max_acceleration = _as_vector(max_acceleration, self._dof, "max_acceleration", nonnegative=True).tolist()
        inp.max_jerk = _as_vector(max_jerk, self._dof, "max_jerk", nonnegative=True).tolist()

        trajectory = Trajectory(self._dof)
        result = Ruckig(self._dof).calculate(inp, trajectory)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f"Ruckig failed to generate trajectory: {result}")

        done = threading.Event()
        with self._lock:
            self._cancel_motion()
            self._motion = (time.perf_counter_ns(), trajectory, goal, done)
        while not done.is_set():
            self._raise_if_stopped()
            await asyncio.sleep(0.005)
        self._raise_if_stopped()

    async def wait(self, seconds: float) -> None:
        """Hold the current target for `seconds`; raise immediately if the loop stops."""
        deadline = time.monotonic() + float(seconds)
        while (remaining := deadline - time.monotonic()) > 0.0:
            self._raise_if_stopped()
            await asyncio.sleep(min(0.01, remaining))
        self._raise_if_stopped()

    async def zero_ft(self) -> None:
        """Zero the fingertip F/T sensor offsets on hardware and re-baseline cleanly."""
        if self.transport is None:
            raise RuntimeError("Call await controller.start() first")
        self._raise_if_stopped()

        def _do():
            with self._io_lock:
                if not self.dry_run:
                    self.transport.zero_ft()
            if self.dry_run:
                if self.state is not None and self.state["ft"] is not None:
                    self._ft_baseline = self.state["ft"].copy()
            else:
                # Allow firmware offset write to settle before enforcing max_force_N again.
                with self._lock:
                    self._ft_baseline = None
                    self._ft_rebaseline_samples = []
                    self._ft_grace_until_ns = time.perf_counter_ns() + int(0.25e9)

        await asyncio.to_thread(_do)

    def start_recording(self, seconds: float = 60.0) -> None:
        """Record every loop tick until `stop_recording()` or `seconds` elapse."""
        fingers = self.layout.fingers if self.layout is not None else 3
        self._recording = _Recording(int(seconds * self.rate_hz) + 1, self._dof, fingers)

    def stop_recording(self) -> dict[str, np.ndarray]:
        """Stop recording and return per-tick NumPy arrays."""
        rec, self._recording = self._recording, None
        if rec is None:
            raise RuntimeError("start_recording() was not called")
        return rec.arrays()

    # ---- internals -------------------------------------------------------

    def _raise_if_stopped(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"controller stopped: {self.error}")
        if self._shut_down:
            raise RuntimeError("controller is stopped")

    def _cancel_motion(self) -> None:
        if self._motion is not None:
            self._motion[3].set()
            self._motion = None

    def _set_state(self, sample: HandSample, qvel: np.ndarray, duty: np.ndarray) -> None:
        self.state = {
            "qpos": sample.qpos.copy(),
            "qvel": qvel.copy(),
            "duty": duty.copy(),
            "current_mA": sample.current_mA.copy(),
            "temp_C": sample.temp_C.copy(),
            "ft": None if sample.ft is None else sample.ft.copy(),
            "error": sample.error,
            "host_ns": sample.host_ns,
        }

    def _motor_current_est(self, sample: HandSample, index: int) -> float | None:
        max_recent = max((abs(float(d[index])) for d in self._recent_duty), default=0.0)
        if max_recent < 3.0:
            return None
        return float(sample.current_mA[index]) / (max_recent / 100.0)

    def _check_sample(self, sample: HandSample, *, driven: tuple[int, ...] | list[int]) -> None:
        if sample.error:
            raise RuntimeError(f"firmware error register 0x{sample.error:04x}")
        if not (
            np.all(np.isfinite(sample.qpos))
            and np.all(np.isfinite(sample.current_mA))
            and np.all(np.isfinite(sample.temp_C))
        ):
            raise RuntimeError("non-finite telemetry sample")

        for i in range(self._dof):
            if sample.temp_C[i] > self.max_temp:
                raise RuntimeError(f"{JOINT_NAMES[i]} at {sample.temp_C[i]:.1f} C (limit {self.max_temp:.0f} C)")
            if abs(sample.current_mA[i]) > self.max_current_mA:
                raise RuntimeError(
                    f"{JOINT_NAMES[i]} supply current {sample.current_mA[i]:.0f} mA "
                    f"(limit {self.max_current_mA:.0f} mA)"
                )
            motor_i = self._motor_current_est(sample, i)
            if motor_i is not None and motor_i > self.max_motor_current_mA:
                raise RuntimeError(
                    f"{JOINT_NAMES[i]} estimated motor current {motor_i:.0f} mA "
                    f"(limit {self.max_motor_current_mA:.0f} mA)"
                )

        for i in driven:
            lo, hi = JOINT_LIMITS[i]
            if not (lo + self.limit_margin_rad <= sample.qpos[i] <= hi - self.limit_margin_rad):
                raise RuntimeError(
                    f"{JOINT_NAMES[i]} at {np.rad2deg(sample.qpos[i]):.1f} deg, within "
                    f"{np.rad2deg(self.limit_margin_rad):.1f} deg of limit "
                    f"[{np.rad2deg(lo):.0f}, {np.rad2deg(hi):.0f}]"
                )

        if self.max_force_N is not None and sample.ft is not None:
            now_ns = time.perf_counter_ns()
            if now_ns < self._ft_grace_until_ns:
                return
            if self._ft_baseline is None:
                self._ft_rebaseline_samples.append(sample.ft.copy())
                if len(self._ft_rebaseline_samples) >= 5:
                    self._ft_baseline = np.median(np.stack(self._ft_rebaseline_samples, axis=0), axis=0)
                    self._ft_rebaseline_samples.clear()
                return
            delta_f = sample.ft[:, :3] - self._ft_baseline[:, :3]
            norms = np.linalg.norm(delta_f, axis=1)
            peak = float(np.max(norms))
            if peak > self.max_force_N:
                finger = int(np.argmax(norms)) + 1
                raise RuntimeError(f"F{finger} fingertip force {peak:.2f} N exceeds max_force_N {self.max_force_N:.2f} N")

    def _fail(self, reason: str) -> None:
        if self.error is None:
            self.error = reason
        try:
            self._send_zero(repeat=3)
        except Exception:
            pass
        self._stop.set()

    def _compute_command(self, now_ns: int, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        with self._lock:
            if self._mode == "impedance":
                if self._motion is not None:
                    self._step_motion(now_ns)
                q_des = self.q_desired.copy()
                qd_des = self.qd_desired.copy()
                duty = self._kp * (q_des - q) + self._kd * (qd_des - qd) + self.duty_ff
                if self._friction.any():
                    duty = duty + self._friction * np.tanh(qd_des / self.friction_velocity)
                duty = np.clip(duty, -self.max_duty, self.max_duty)
                return q_des, qd_des, duty, True
            duty = np.clip(self.duty.copy(), -self.max_duty, self.max_duty)
            return q.copy(), np.zeros(self._dof, dtype=float), duty, False

    def _run(self) -> None:
        period_ns = round(1e9 / self.rate_hz)
        if self.realtime_priority:
            self.thread_priority = _prioritize_current_thread(1.0 / self.rate_hz)

        deadline = previous = time.perf_counter_ns()
        tick = 0
        try:
            while not self._stop.is_set():
                now = time.perf_counter_ns()
                if deadline > now:
                    time.sleep((deadline - now) / 1e9)
                    now = time.perf_counter_ns()
                if now - deadline >= period_ns:
                    self.stats["overruns"] += 1
                    deadline = now
                scheduled = deadline
                deadline += period_ns
                self.stats["max_interval_ms"] = max(self.stats["max_interval_ms"], (now - previous) / 1e6)
                previous = now

                io_start = time.perf_counter_ns()
                with self._io_lock:
                    sample = self.transport.read()
                qvel = self._vel.update(sample.host_ns, sample.qpos)
                q_des, qd_des, duty_cmd, is_impedance = self._compute_command(now, sample.qpos, qvel)

                if is_impedance:
                    err = float(np.max(np.abs(q_des - sample.qpos)))
                    self.stats["max_tracking_error"] = max(self.stats["max_tracking_error"], err)
                    if self.max_tracking_error is not None and err > self.max_tracking_error:
                        return self._fail(
                            f"tracking error {err:.3f} rad exceeds {self.max_tracking_error:.3f} rad"
                        )

                # Quantize to protocol 0.1% resolution so logged and driven checks match wire output.
                duty_wire = np.zeros(self._dof, dtype=float) if self.dry_run else (np.rint(duty_cmd * 10.0) / 10.0)
                driven = [i for i, d in enumerate(duty_wire) if d != 0.0]
                self._check_sample(sample, driven=driven)

                if not self.dry_run:
                    with self._io_lock:
                        self.transport.send_duty(duty_wire)
                    self._recent_duty.append(duty_wire)
                    self.stats["sends"] += 1
                io_ns = time.perf_counter_ns() - io_start

                self._set_state(sample, qvel, duty_wire)
                rec = self._recording
                if rec is not None:
                    rec.append(now, scheduled, io_ns, q_des, qd_des, duty_wire, self.state)

                tick += 1
                self.stats["ticks"] = tick
        except Exception as exc:
            self._fail(f"control loop error: {exc}")

    def _step_motion(self, now_ns: int) -> None:
        started, trajectory, goal, done = self._motion
        t = (now_ns - started) * 1e-9
        if t >= trajectory.duration:
            self.q_desired = goal.copy()
            self.qd_desired = np.zeros(self._dof, dtype=float)
            self._motion = None
            done.set()
        else:
            pos, vel, _ = trajectory.at_time(t)
            self.q_desired = np.asarray(pos, dtype=float)
            self.qd_desired = np.asarray(vel, dtype=float)
