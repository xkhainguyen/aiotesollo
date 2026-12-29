"""Kinematic forward kinematics and clearance checks with the bundled DG-3F-M MuJoCo model.

Requires `mujoco` (`pip install "aiotesollo[sim]"`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .hand import DOF, FINGERS

MODEL_DIR = Path(__file__).resolve().parent / "models" / "dg3f_m"
DEFAULT_XML = MODEL_DIR / "dg3f_m.xml"
MJCF_JOINTS = tuple(f"j_dg_{f}_{j}" for f in range(1, 4) for j in range(1, 5))
TIP_SITES = tuple(f"l_dg_{f}_tip_origin" for f in range(1, 4))


class HandModel:
    """Tesollo DG-3F-M kinematic model, posed with aiotesollo's 12 joint angles (rad)."""

    def __init__(self, xml_path: str | Path | None = None) -> None:
        import mujoco

        self._mujoco = mujoco
        path = DEFAULT_XML if xml_path is None else Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self._qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in MJCF_JOINTS])
        self._tip_ids = np.array([self.model.site(n).id for n in TIP_SITES])

        self.geoms: dict[str, list[int]] = {part: [] for part in (*FINGERS, "palm")}
        for geom_id in range(self.model.ngeom):
            name = self.model.geom(geom_id).name
            if not name or name == "visual_floor":
                continue
            if name.startswith("l_dg_1_"):
                self.geoms["F1"].append(int(geom_id))
            elif name.startswith("l_dg_2_"):
                self.geoms["F2"].append(int(geom_id))
            elif name.startswith("l_dg_3_"):
                self.geoms["F3"].append(int(geom_id))
            elif name.startswith(("l_dg_base", "l_dg_mount")):
                self.geoms["palm"].append(int(geom_id))
        self._fromto = np.zeros(6, dtype=float)

    def pose(self, q) -> None:
        arr = np.asarray(q, dtype=float)
        if arr.shape != (DOF,):
            raise ValueError(f"expected {DOF} joint angles, got {arr.shape}")
        self.data.qpos[self._qadr] = arr
        self._mujoco.mj_kinematics(self.model, self.data)

    def tip_positions(self, q=None) -> np.ndarray:
        """Return (3, 3) fingertip site positions (m) in the model world frame."""
        if q is not None:
            self.pose(q)
        return self.data.site_xpos[self._tip_ids].copy()

    def distance(self, a: int, b: int, cutoff: float) -> float:
        """Closest distance between two posed geoms (m), capped at `cutoff`."""
        gap = float(np.linalg.norm(self.data.geom_xpos[a] - self.data.geom_xpos[b]))
        if gap - self.model.geom_rbound[a] - self.model.geom_rbound[b] > cutoff:
            return float(cutoff)
        return float(self._mujoco.mj_geomDistance(self.model, self.data, a, b, cutoff, self._fromto))

    def clearance(self, finger: str, reference, margin: float) -> "Clearance":
        if finger not in FINGERS:
            raise ValueError(f"finger must be one of {FINGERS}, got {finger!r}")
        return Clearance(self, finger, reference, margin)


class Clearance:
    """Self-collision margin for one finger relative to the rest of the hand."""

    def __init__(self, model: HandModel, finger: str, reference, margin: float) -> None:
        self.model = model
        self.margin = float(margin)
        self.cutoff = self.margin + 0.02
        model.pose(reference)
        self.pairs: list[tuple[int, int]] = []
        self.floors: list[float] = []
        for part, geoms in model.geoms.items():
            if part == finger:
                continue
            for a in model.geoms[finger]:
                for b in geoms:
                    gap = model.distance(a, b, self.cutoff)
                    if part == "palm" and gap < self.margin:
                        continue
                    self.pairs.append((a, b))
                    self.floors.append(min(self.margin, 0.5 * gap))

    def slack(self, q) -> float:
        """Smallest (distance - allowed minimum) across all checked pairs (m); negative means too close."""
        self.model.pose(q)
        if not self.pairs:
            return self.cutoff
        return min(self.model.distance(a, b, self.cutoff) - floor for (a, b), floor in zip(self.pairs, self.floors))
