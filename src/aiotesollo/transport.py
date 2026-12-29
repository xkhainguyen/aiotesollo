"""Developer Mode TCP transport, cross-platform Ethernet binding, and MuJoCo transport.

Speaks Tesollo's Developer Mode TCP protocol (Delto Gripper Control Manual v2.0,
chapter 1) using only the Python standard library. Works identically on Linux
and macOS without external vendor binaries.

`TcpTransport` wraps the socket protocol with cross-platform interface binding
(`SO_BINDTODEVICE` on Linux, `IP_BOUND_IF` on macOS, plus Linux `169.254.x.x`
auto-detection). `MujocoTransport` exposes the exact same interface backed by
`TesolloSim`, enabling `TesolloController("mujoco")` for offline development
and multi-robot composition with `aioflexiv`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import select
import socket
import struct
import subprocess
import sys
import time
from typing import Protocol

import numpy as np

from .hand import (
    DEFAULT_HOME_QPOS,
    DEFAULT_IP,
    DEFAULT_PORT,
    DOF,
    FT_SENSORS,
    MODELS,
    ModelSpec,
    SENSOR_NAMES,
)

CMD_GET_DATA = 0x01
CMD_SET_DUTY = 0x05
CMD_GET_INFO = 0x08
CMD_SET_FT_OFFSET = 0x0B
READ_COMMANDS = frozenset({CMD_GET_DATA, CMD_GET_INFO})

CODE_POSITION = 0x01
CODE_CURRENT = 0x02
CODE_TEMPERATURE = 0x03
CODE_VELOCITY = 0x04
CODE_SENSOR = 0x05
CODE_ERROR = 0x07  # firmware 3.0+: 2-byte error register after other data

HEADER_BYTES = 3  # length (uint16 BE, includes header) + command (uint8)
BYTES_PER_MOTOR = 8  # id (B), pos (h), current (h), temp (h), vel (b)
FT_BYTES_PER_FINGER = 12  # Fx Fy Fz in 0.1 N, Tx Ty Tz in 1 mN*m, 6 x int16 BE
MAX_REPLY_BYTES = 1024
DUTY_STEPS_PER_PERCENT = 10  # int16 on the wire in 0.1% steps, -1000..1000


class HandNotAnswering(TimeoutError):
    """Raised when the hand does not reply to a Developer Mode read request."""


@dataclass(frozen=True)
class HandInfo:
    product_id: int
    firmware: tuple[int, int]
    sensor_code: int | None
    sensor_byte: int | None
    raw: bytes = b""


@dataclass(frozen=True)
class HandSample:
    """One telemetry frame in SI units (rad, mA, C, N, N*m)."""

    qpos: np.ndarray        # (motors,) rad
    raw_vel: np.ndarray     # (motors,) raw protocol int8 velocity units
    current_mA: np.ndarray  # (motors,) unsigned supply current (mA)
    temp_C: np.ndarray      # (motors,) deg C
    ft: np.ndarray | None   # (fingers, 6) [Fx, Fy, Fz (N), Tx, Ty, Tz (Nm)] or None
    error: int | None       # firmware error bitmask (0 = ok) or None
    host_ns: int            # time.perf_counter_ns() when received


class Layout:
    """Request packet and reply parser for a connected Tesollo model."""

    def __init__(self, info: HandInfo, *, read_sensor: bool = True, pos_scale_deg: float | None = None) -> None:
        pid = info.product_id
        if pid not in MODELS:
            raise ValueError(
                f"Unknown Tesollo product ID 0x{pid:04X} "
                "(legacy DG-3F-B 0x3F01 uses an older format)"
            )
        spec: ModelSpec = MODELS[pid]
        self.spec = spec
        self.name = spec.name
        self.motors = spec.motors
        self.fingers = spec.fingers
        self.pos_scale_deg = pos_scale_deg or spec.pos_scale_deg

        code = info.sensor_code or 0
        self.sensor_name = SENSOR_NAMES.get(code, f"unknown (0x{code:02X})")
        self.read_ft = bool(read_sensor and code in FT_SENSORS)
        self.read_error = info.firmware[0] >= 3

        codes = [CODE_POSITION, CODE_CURRENT, CODE_TEMPERATURE, CODE_VELOCITY]
        if self.read_ft:
            codes.append(CODE_SENSOR)
        if self.read_error:
            codes.append(CODE_ERROR)
        self.request = bytes([0x00, 3 + len(codes), CMD_GET_DATA, *codes])

        self.ft_offset = HEADER_BYTES + BYTES_PER_MOTOR * self.motors
        self.error_offset = self.ft_offset + (FT_BYTES_PER_FINGER * self.fingers if self.read_ft else 0)
        self.expected = self.error_offset + (2 if self.read_error else 0)

    def joint_label(self, index: int) -> str:
        per = self.motors // self.fingers
        if index < per * self.fingers:
            return f"F{index // per + 1}J{index % per + 1}"
        return f"base{index - per * self.fingers + 1}"

    def parse(self, reply: bytes, *, host_ns: int | None = None) -> HandSample:
        if len(reply) < self.expected:
            raise ConnectionError(f"reply has {len(reply)} bytes, expected at least {self.expected}")
        q_deg = np.empty(self.motors, dtype=float)
        current = np.empty(self.motors, dtype=float)
        temp = np.empty(self.motors, dtype=float)
        raw_vel = np.empty(self.motors, dtype=float)
        for i in range(self.motors):
            _mid, pos_raw, cur_raw, tmp_raw, vel_raw = struct.unpack_from(
                ">Bhhhb", reply, HEADER_BYTES + BYTES_PER_MOTOR * i
            )
            q_deg[i] = pos_raw * self.pos_scale_deg
            current[i] = float(cur_raw)
            temp[i] = tmp_raw * 0.1
            raw_vel[i] = float(vel_raw)

        ft = None
        if self.read_ft:
            ft = np.empty((self.fingers, 6), dtype=float)
            for f in range(self.fingers):
                raw = struct.unpack_from(">6h", reply, self.ft_offset + FT_BYTES_PER_FINGER * f)
                ft[f, :3] = (raw[0] * 0.1, raw[1] * 0.1, raw[2] * 0.1)
                ft[f, 3:] = (raw[3] * 0.001, raw[4] * 0.001, raw[5] * 0.001)

        error = struct.unpack_from(">H", reply, self.error_offset)[0] if self.read_error else None
        return HandSample(
            qpos=np.deg2rad(q_deg),
            raw_vel=raw_vel,
            current_mA=current,
            temp_C=temp,
            ft=ft,
            error=error,
            host_ns=time.perf_counter_ns() if host_ns is None else host_ns,
        )


def describe(info: HandInfo, layout: Layout) -> str:
    sensor = layout.sensor_name
    if info.sensor_byte is not None and info.sensor_code:
        sensor += f" (finger byte 0x{info.sensor_byte:02X})"
    if info.sensor_code is None:
        sensor = "not reported by this firmware"
    return f"{layout.name} | firmware {info.firmware[0]}.{info.firmware[1]} | sensor: {sensor}"


def pack_duty_packet(duty_percent: np.ndarray | list[float]) -> bytes:
    """Encode duty commands (% in [-100, 100]) into a CMD_SET_DUTY packet."""
    steps = np.clip(np.rint(np.asarray(duty_percent, dtype=float) * DUTY_STEPS_PER_PERCENT), -1000, 1000).astype(int)
    packet = bytearray(struct.pack(">HB", HEADER_BYTES + 3 * len(steps), CMD_SET_DUTY))
    for i, d in enumerate(steps):
        packet += struct.pack(">Bh", i + 1, int(d))
    return bytes(packet)


# ---- cross-platform interface binding ------------------------------------


def _interface_exists(name: str) -> bool:
    try:
        socket.if_nametoindex(name)
        return True
    except OSError:
        return False


def _detect_linux_link_local_interface(target_ip: str = DEFAULT_IP) -> str | None:
    prefix = ".".join(target_ip.split(".")[:2]) + "."
    try:
        res = subprocess.run(
            ["ip", "-o", "-4", "addr", "show", "up"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[2] == "inet" and parts[3].startswith(prefix):
                    iface = parts[1].split("@")[0]
                    if _interface_exists(iface):
                        return iface
    except Exception:
        pass
    return None


def resolve_interface(interface: str | None, target_ip: str = DEFAULT_IP) -> str | None:
    """Resolve an Ethernet interface spec ('auto', 'none', 'enx...', 'en8')."""
    if interface is None:
        raw = os.environ.get("AIOTESOLLO_INTERFACE", "").strip()
        if not raw or raw.lower() == "none":
            return None
        interface = raw

    cleaned = interface.strip()
    if not cleaned or cleaned.lower() == "none":
        return None

    if cleaned.lower() == "auto":
        env_override = os.environ.get("AIOTESOLLO_INTERFACE", "").strip()
        if env_override:
            return None if env_override.lower() == "none" else env_override
        if sys.platform == "darwin":
            return "en8" if _interface_exists("en8") else None
        if sys.platform.startswith("linux"):
            return _detect_linux_link_local_interface(target_ip)
        return None

    return cleaned


def _configure_socket(sock: socket.socket, timeout: float) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, val in (("TCP_KEEPIDLE", 1), ("TCP_KEEPINTVL", 1), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, opt):
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)
    sock.settimeout(timeout)


def _open_tcp_socket(ip: str, port: int, *, timeout: float, interface: str | None) -> tuple[socket.socket, str | None]:
    resolved = resolve_interface(interface, ip)
    if resolved is None:
        sock = socket.create_connection((ip, port), timeout=2.0)
        _configure_socket(sock, timeout)
        return sock, None

    index = socket.if_nametoindex(resolved)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "darwin":
            sock.setsockopt(socket.IPPROTO_IP, getattr(socket, "IP_BOUND_IF", 25), index)
        elif sys.platform.startswith("linux") and hasattr(socket, "SO_BINDTODEVICE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, resolved.encode() + b"\0")
        else:
            raise OSError("Explicit interface binding is unsupported on this platform; pass interface='none'")
        sock.settimeout(2.0)
        sock.connect((ip, port))
        _configure_socket(sock, timeout)
    except BaseException:
        sock.close()
        raise
    return sock, resolved


# ---- Transport protocol & implementations --------------------------------


class HandTransport(Protocol):
    name: str
    info: HandInfo | None
    layout: Layout | None

    def connect(self) -> tuple[HandInfo, Layout]: ...
    def read(self) -> HandSample: ...
    def send_duty(self, duty_percent: np.ndarray) -> None: ...
    def zero_ft(self) -> None: ...
    def close(self) -> None: ...


class TcpTransport:
    """Developer Mode TCP transport for a physical Tesollo hand."""

    name = "tcp"

    def __init__(
        self,
        ip: str = DEFAULT_IP,
        *,
        port: int = DEFAULT_PORT,
        interface: str | None = "auto",
        timeout: float = 0.1,
        read_only: bool = False,
        read_sensor: bool = True,
    ) -> None:
        self.ip = str(ip)
        self.port = int(port)
        self.interface = interface
        self.bound_interface: str | None = None
        self.timeout = float(timeout)
        self.read_only = bool(read_only)
        self.read_sensor = bool(read_sensor)
        self.sock: socket.socket | None = None
        self.info: HandInfo | None = None
        self.layout: Layout | None = None

    def connect(self) -> tuple[HandInfo, Layout]:
        self.sock, self.bound_interface = _open_tcp_socket(
            self.ip, self.port, timeout=self.timeout, interface=self.interface
        )
        try:
            self.info = self._get_info()
            self.layout = Layout(self.info, read_sensor=self.read_sensor)
            return self.info, self.layout
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("the hand closed the connection")
            buf += chunk
        return bytes(buf)

    def _drain(self) -> None:
        assert self.sock is not None
        # Protocol has no transaction IDs; drop any late reply before issuing a new read.
        while select.select([self.sock], [], [], 0)[0]:
            if not self.sock.recv(4096):
                raise ConnectionError("the hand closed the connection")

    def _request(self, packet: bytes) -> bytes:
        if self.sock is None:
            raise ConnectionError("transport is not connected")
        if packet[2] not in READ_COMMANDS:
            raise ValueError(f"_request only sends read commands, not 0x{packet[2]:02X}")
        self._drain()
        self.sock.sendall(packet)
        try:
            head = self._recv_exact(2)
            length = struct.unpack(">H", head)[0]
            if not (HEADER_BYTES <= length <= MAX_REPLY_BYTES):
                raise ConnectionError(f"reply declares {length} bytes")
            reply = head + self._recv_exact(length - 2)
        except (socket.timeout, TimeoutError) as exc:
            raise HandNotAnswering(
                f"No response from {self.ip}:{self.port}. "
                "Check palm Developer switch and close other clients."
            ) from exc
        if reply[2] != packet[2]:
            raise ConnectionError(f"reply command 0x{reply[2]:02X}, expected 0x{packet[2]:02X}")
        return reply

    def _get_info(self) -> HandInfo:
        reply = self._request(bytes([0x00, 0x03, CMD_GET_INFO]))
        if len(reply) < 7:
            raise ConnectionError(f"short info reply: {reply.hex(' ')}")
        has_option = len(reply) >= 9
        return HandInfo(
            product_id=struct.unpack_from(">H", reply, 3)[0],
            firmware=(reply[5], reply[6]),
            sensor_code=reply[7] if has_option else None,
            sensor_byte=reply[8] if has_option else None,
            raw=reply,
        )

    def read(self) -> HandSample:
        assert self.layout is not None
        reply = self._request(self.layout.request)
        return self.layout.parse(reply, host_ns=time.perf_counter_ns())

    def send_duty(self, duty_percent: np.ndarray) -> None:
        if self.read_only:
            raise ValueError("transport was opened read-only")
        if self.sock is None:
            raise ConnectionError("transport is not connected")
        self.sock.sendall(pack_duty_packet(duty_percent))

    def zero_ft(self) -> None:
        if self.read_only:
            raise ValueError("transport was opened read-only")
        if self.sock is None:
            raise ConnectionError("transport is not connected")
        self.sock.sendall(bytes([0x00, 0x03, CMD_SET_FT_OFFSET]))


class MujocoTransport:
    """In-process MuJoCo DG-3F-M transport for `TesolloController("mujoco")`."""

    name = "mujoco"

    def __init__(
        self,
        *,
        rate_hz: float = 200.0,
        initial_qpos: np.ndarray | None = None,
        xml_path: str | None = None,
        supply_voltage: float = 24.0,
    ) -> None:
        self._rate_hz = float(rate_hz)
        self._initial_qpos = DEFAULT_HOME_QPOS.copy() if initial_qpos is None else np.asarray(initial_qpos, dtype=float).copy()
        self._xml_path = xml_path
        self._supply_voltage = float(supply_voltage)
        self.sim = None
        self.info: HandInfo | None = None
        self.layout: Layout | None = None
        self._last_duty = np.zeros(DOF, dtype=float)
        self._ft_offset = np.zeros((3, 6), dtype=float)

    def connect(self) -> tuple[HandInfo, Layout]:
        from .sim import TesolloSim

        self.sim = TesolloSim(
            xml_path=self._xml_path,
            control_hz=self._rate_hz,
            supply_voltage=self._supply_voltage,
        )
        self.sim.reset(self._initial_qpos)
        self.info = HandInfo(product_id=0x3F02, firmware=(3, 0), sensor_code=0x01, sensor_byte=0x07)
        self.layout = Layout(self.info, read_sensor=True)
        return self.info, self.layout

    def read(self) -> HandSample:
        assert self.sim is not None
        q = self.sim.q
        qd = self.sim.qd
        # Approximate unsigned supply current (mA) proportional to |duty|.
        est_current = np.abs(self._last_duty) * 4.0
        ft = np.zeros((3, 6), dtype=float) - self._ft_offset
        return HandSample(
            qpos=q,
            raw_vel=np.clip(np.rad2deg(qd), -127, 127),
            current_mA=est_current,
            temp_C=np.full(DOF, 32.0, dtype=float),
            ft=ft,
            error=0,
            host_ns=time.perf_counter_ns(),
        )

    def send_duty(self, duty_percent: np.ndarray) -> None:
        assert self.sim is not None
        self._last_duty = np.asarray(duty_percent, dtype=float).copy()
        self.sim.step_duty(self._last_duty)

    def zero_ft(self) -> None:
        self._ft_offset = np.zeros((3, 6), dtype=float)

    def close(self) -> None:
        self.sim = None
