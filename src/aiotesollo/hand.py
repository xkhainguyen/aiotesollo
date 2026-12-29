"""Tesollo DG-3F-M constants, model table, joint limits, and helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_IP = "169.254.186.72"
DEFAULT_PORT = 502

DOF = 12
FINGERS = ("F1", "F2", "F3")
JOINT_NAMES = tuple(f"{finger}J{slot}" for finger in FINGERS for slot in range(1, 5))
FT_AXES = ("fx_N", "fy_N", "fz_N", "tx_Nm", "ty_Nm", "tz_Nm")


@dataclass(frozen=True)
class ModelSpec:
    product_id: int
    name: str
    motors: int
    fingers: int
    pos_scale_deg: float


# Product ID -> model geometry and encoder resolution (Delto Gripper Control Manual v2.0).
MODELS: dict[int, ModelSpec] = {
    0x1F02: ModelSpec(0x1F02, "DG-1F-M", 3, 1, 0.1),
    0x2F02: ModelSpec(0x2F02, "DG-2F-M", 6, 2, 0.1),
    0x3F02: ModelSpec(0x3F02, "DG-3F-M", 12, 3, 0.1),
    0x4F02: ModelSpec(0x4F02, "DG-4F-M", 18, 4, 0.1),
    0x5F02: ModelSpec(0x5F02, "DG-5F-M", 20, 5, 0.1),
    0x5F12: ModelSpec(0x5F12, "DG-5F-M left", 20, 5, 0.1),
    0x5F22: ModelSpec(0x5F22, "DG-5F-M right", 20, 5, 0.1),
    0x5F14: ModelSpec(0x5F14, "DG-5F-S left", 20, 5, 0.01),
    0x5F24: ModelSpec(0x5F24, "DG-5F-S right", 20, 5, 0.01),
    0x5F34: ModelSpec(0x5F34, "DG-5F-S15 left", 15, 5, 0.01),
    0x5F44: ModelSpec(0x5F44, "DG-5F-S15 right", 15, 5, 0.01),
}

SENSOR_NAMES: dict[int, str] = {
    0x00: "none",
    0x01: "6-axis F/T",
    0x02: "3-axis force",
    0x03: "tactile (M)",
    0x04: "4-axis F/T",
    0x05: "tactile (S)",
}
FT_SENSORS = frozenset({0x01, 0x02, 0x04})

# Raw motor-coordinate limits in degrees from Tesollo DG-3F-M Hardware Manual EN
# v2.1.0, section 3.3.1 "Motor sequence". Matches Developer Mode encoder readings
# and duty directions (differs from the published URDF bounds).
JOINT_LIMITS_DEG = np.array(
    [
        (-73.0, 73.0), (-90.0, 90.0), (0.0, 178.0), (-90.0, 105.0),
        (-86.0, 53.0), (-90.0, 90.0), (0.0, 178.0), (-90.0, 105.0),
        (-53.0, 86.0), (-90.0, 90.0), (0.0, 178.0), (-90.0, 105.0),
    ],
    dtype=float,
)
JOINT_LIMITS = np.deg2rad(JOINT_LIMITS_DEG)

# Safe open neutral posture (rad): fingers spread slightly, mid-flexion, clear of limits.
DEFAULT_HOME_QPOS = np.deg2rad(
    np.array(
        [
            0.0, 0.0, 55.0, 28.0,
            -25.0, 0.0, 55.0, 28.0,
            25.0, 0.0, 55.0, 28.0,
        ],
        dtype=float,
    )
)

# Approximate rigid-body mass (kg) from the vendor DG-3F-M CAD inertial model
# (useful as a starting estimate when configuring an aioflexiv ToolPayload).
DG3F_M_NOMINAL_MASS_KG = 1.002


def is_mujoco_target(target: str | None) -> bool:
    return isinstance(target, str) and target.strip().lower() in {"mujoco", "sim"}


def outside_limits(qpos, *, margin: float = 0.0) -> list[int]:
    """Return indices of joints outside JOINT_LIMITS shrunk by `margin` (rad)."""
    q = np.asarray(qpos, dtype=float)
    low = JOINT_LIMITS[:, 0] + margin
    high = JOINT_LIMITS[:, 1] - margin
    return [int(j) for j in np.flatnonzero((q < low) | (q > high))]


def parse_joint(name: str, *, motors: int = DOF, per_finger: int = 4) -> int:
    """Parse 'F1J3', 'f1 j3', or 1-based motor index into 0-based motor index."""
    s = name.upper().replace(" ", "")
    if s.startswith("F") and "J" in s:
        f_str, j_str = s[1:].split("J", 1)
        f_idx, j_idx = int(f_str), int(j_str)
        if not (1 <= j_idx <= per_finger):
            raise ValueError(f"joint slot out of range in {name!r}")
        index = (f_idx - 1) * per_finger + (j_idx - 1)
    else:
        index = int(s) - 1
    if not (0 <= index < motors):
        raise ValueError(f"no joint {name!r}")
    return index
