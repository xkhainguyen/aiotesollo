from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .controller import MAX_DUTY_CAP, TesolloController
from .hand import (
    DEFAULT_HOME_QPOS,
    DEFAULT_IP,
    DEFAULT_PORT,
    DG3F_M_NOMINAL_MASS_KG,
    DOF,
    FINGERS,
    FT_AXES,
    JOINT_LIMITS,
    JOINT_LIMITS_DEG,
    JOINT_NAMES,
    MODELS,
    ModelSpec,
    is_mujoco_target,
    outside_limits,
    parse_joint,
)
from .transport import (
    HandInfo,
    HandNotAnswering,
    HandSample,
    Layout,
    MujocoTransport,
    TcpTransport,
    describe,
    resolve_interface,
)

try:
    __version__ = version("aiotesollo")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "TesolloController",
    "MAX_DUTY_CAP",
    "DEFAULT_HOME_QPOS",
    "DEFAULT_IP",
    "DEFAULT_PORT",
    "DG3F_M_NOMINAL_MASS_KG",
    "DOF",
    "FINGERS",
    "FT_AXES",
    "JOINT_LIMITS",
    "JOINT_LIMITS_DEG",
    "JOINT_NAMES",
    "MODELS",
    "ModelSpec",
    "HandInfo",
    "HandNotAnswering",
    "HandSample",
    "Layout",
    "MujocoTransport",
    "TcpTransport",
    "describe",
    "is_mujoco_target",
    "outside_limits",
    "parse_joint",
    "resolve_interface",
]
