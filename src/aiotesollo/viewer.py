"""Live browser 3D viewer, interactive controller, and offline replay for Tesollo DG-3F-M.

Powered by `viser` and the bundled MuJoCo model (`pip install "aiotesollo[viewer]"`).
Runs read-only (`dry_run=True`, zero motor commands) by default; pass `control=True`
(CLI `--control`) to enable interactive impedance/duty control with an explicit Enable
toggle and immediate Zero-Duty E-Stop button, or pass `--replay FILE.npz` to inspect
a recorded rollout offline without hardware.
"""
from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import time

import numpy as np

from .controller import TesolloController
from .hand import (
    DEFAULT_HOME_QPOS,
    DOF,
    FINGERS,
    JOINT_LIMITS,
    JOINT_LIMITS_DEG,
    JOINT_NAMES,
    is_mujoco_target,
)
from .model import HandModel

_BASE_COLOR = (58, 66, 76)
_LINK_COLOR = (196, 204, 214)
_TIP_COLOR = (74, 82, 92)
_GHOST_COLOR = (242, 168, 146)
_FORCE_COLOR = (210, 72, 54)
_WARN_COLOR = (228, 158, 42)
_ALERT_COLOR = (215, 62, 52)
_FIXTURE_COLOR = (220, 224, 230)

_FINGER_PLOT_COLORS = ("#c0392b", "#2471a3", "#1e8449")
_JOINT_PLOT_COLORS = ("#c0392b", "#2471a3", "#1e8449", "#b9770e")

# Safe joint presets (rad). Straight/Open move fingertips wide outward; Neutral is DEFAULT_HOME_QPOS.
PRESET_POSES: dict[str, np.ndarray] = {
    "Straight": np.deg2rad([0.0, 0.0, 10.0, 0.0, -60.0, 0.0, 10.0, 0.0, 60.0, 0.0, 10.0, 0.0]),
    "Open": np.deg2rad([0.0, 0.0, 25.0, 10.0, -60.0, 0.0, 25.0, 10.0, 60.0, 0.0, 25.0, 10.0]),
    "Neutral": DEFAULT_HOME_QPOS.copy(),
    "Tripod Pinch": np.deg2rad([0.0, 0.0, 62.0, 42.0, -60.0, 0.0, 62.0, 42.0, 60.0, 0.0, 62.0, 42.0]),
}


def _geom_color(name: str) -> tuple[int, int, int]:
    if name.startswith(("l_dg_base", "l_dg_mount")):
        return _BASE_COLOR
    if "_tip" in name:
        return _TIP_COLOR
    return _LINK_COLOR


def _geom_finger(name: str) -> int | None:
    if name.startswith("l_dg_1_"):
        return 0
    if name.startswith("l_dg_2_"):
        return 1
    if name.startswith("l_dg_3_"):
        return 2
    return None


def _extract_mesh_geoms(
    hand_model: HandModel,
) -> list[tuple[int, str, np.ndarray, np.ndarray, tuple[int, int, int], int | None]]:
    mj = hand_model.model
    out = []
    for gid in range(mj.ngeom):
        name = mj.geom(gid).name
        if not name or name == "visual_floor":
            continue
        mid = int(mj.geom_dataid[gid])
        if mid < 0:
            continue
        v_adr, v_num = int(mj.mesh_vertadr[mid]), int(mj.mesh_vertnum[mid])
        f_adr, f_num = int(mj.mesh_faceadr[mid]), int(mj.mesh_facenum[mid])
        verts = mj.mesh_vert[v_adr : v_adr + v_num].astype(np.float32)
        faces = mj.mesh_face[f_adr : f_adr + f_num].astype(np.uint32)
        out.append((gid, name, verts, faces, _geom_color(name), _geom_finger(name)))
    return out


def _xmat_to_wxyz(mujoco_mod, xmat_flat: np.ndarray) -> np.ndarray:
    quat = np.empty(4, dtype=np.float64)
    mujoco_mod.mju_mat2Quat(quat, xmat_flat)
    return quat


def _mount_transform(mount: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, t)` mapping model-up coordinates into display coordinates."""
    if mount == "down":
        rot = np.diag([1.0, -1.0, -1.0])
        trans = np.array([0.0, 0.0, 0.30], dtype=float)
        return rot, trans
    return np.eye(3, dtype=float), np.zeros(3, dtype=float)


def _default_camera_pose(mount: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return `(position, look_at)` framing the DG-3F-M hand cleanly at ~0.41 m."""
    if mount == "down":
        return (0.30, -0.26, 0.22), (0.0, 0.0, 0.13)
    return (0.30, -0.26, 0.27), (0.0, 0.0, 0.16)


def _display_to_model(pos_display: np.ndarray, mount: str) -> np.ndarray:
    rot, trans = _mount_transform(mount)
    return rot.T @ (np.asarray(pos_display, dtype=float) - trans)


def _load_fixture_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Load an STL/OBJ/PLY fixture mesh and return `(vertices, faces, default_scale)`."""
    import trimesh

    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle mesh found in {path}")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    extent = float(np.max(verts.max(axis=0) - verts.min(axis=0))) if len(verts) else 0.0
    default_scale = 0.001 if extent > 2.0 else 1.0
    return verts, faces, default_scale


class _TelemetryPlots:
    """Rolling uplot charts for fingertip force, joint tracking, duty, and current."""

    def __init__(self, server, *, max_samples: int = 200) -> None:
        from viser import uplot

        self._uplot = uplot
        self._max_samples = int(max_samples)
        self._finger_idx = 0
        self._t: deque[float] = deque(maxlen=self._max_samples)
        self._ft: deque[np.ndarray] = deque(maxlen=self._max_samples)
        self._q: deque[np.ndarray] = deque(maxlen=self._max_samples)
        self._q_cmd: deque[np.ndarray] = deque(maxlen=self._max_samples)
        self._duty: deque[np.ndarray] = deque(maxlen=self._max_samples)
        self._cur: deque[np.ndarray] = deque(maxlen=self._max_samples)
        self._last_window: tuple[np.ndarray, ...] | None = None

        t0 = np.array([0.0, 1.0], dtype=np.float64)
        z0 = np.zeros(2, dtype=np.float64)
        scales_x = {"x": uplot.Scale(time=False)}

        finger_dd = server.gui.add_dropdown("Plot finger", options=FINGERS, initial_value="F1")

        @finger_dd.on_update
        def _on_finger(_event) -> None:
            self._finger_idx = FINGERS.index(str(finger_dd.value))
            self.refresh()

        clear_btn = server.gui.add_button("Clear plot history")

        @clear_btn.on_click
        def _on_clear(_event) -> None:
            self.clear()

        self._ft_plot = server.gui.add_uplot(
            data=(t0, z0, z0, z0),
            series=(
                uplot.Series(label="t (s)"),
                *(uplot.Series(label=f, stroke=_FINGER_PLOT_COLORS[i], width=1.8) for i, f in enumerate(FINGERS)),
            ),
            title="Fingertip force |dF| (N)",
            scales=scales_x,
            aspect=1.9,
        )
        self._q_plot = server.gui.add_uplot(
            data=(t0, z0, z0, z0, z0, z0, z0, z0, z0),
            series=(
                uplot.Series(label="t (s)"),
                *(uplot.Series(label=f"J{k+1}", stroke=_JOINT_PLOT_COLORS[k], width=1.8) for k in range(4)),
                *(
                    uplot.Series(label=f"J{k+1} cmd", stroke=_JOINT_PLOT_COLORS[k], width=1.2, dash=(4.0, 4.0))
                    for k in range(4)
                ),
            ),
            title="Joint angles actual vs target (deg)",
            scales=scales_x,
            aspect=1.9,
        )
        self._duty_plot = server.gui.add_uplot(
            data=(t0, z0, z0, z0, z0),
            series=(
                uplot.Series(label="t (s)"),
                *(uplot.Series(label=f"J{k+1}", stroke=_JOINT_PLOT_COLORS[k], width=1.6) for k in range(4)),
            ),
            title="PWM duty (%)",
            scales=scales_x,
            aspect=2.1,
        )
        self._cur_plot = server.gui.add_uplot(
            data=(t0, z0, z0, z0, z0),
            series=(
                uplot.Series(label="t (s)"),
                *(uplot.Series(label=f"J{k+1}", stroke=_JOINT_PLOT_COLORS[k], width=1.6) for k in range(4)),
            ),
            title="Supply current (mA)",
            scales=scales_x,
            aspect=2.1,
        )

    def clear(self) -> None:
        self._t.clear()
        self._ft.clear()
        self._q.clear()
        self._q_cmd.clear()
        self._duty.clear()
        self._cur.clear()

    def append(
        self,
        t_s: float,
        ft_norms: np.ndarray,
        q_deg: np.ndarray,
        q_cmd_deg: np.ndarray,
        duty: np.ndarray,
        current_mA: np.ndarray,
    ) -> None:
        self._t.append(float(t_s))
        self._ft.append(np.asarray(ft_norms, dtype=np.float64).copy())
        self._q.append(np.asarray(q_deg, dtype=np.float64).copy())
        self._q_cmd.append(np.asarray(q_cmd_deg, dtype=np.float64).copy())
        self._duty.append(np.asarray(duty, dtype=np.float64).copy())
        self._cur.append(np.asarray(current_mA, dtype=np.float64).copy())

    def set_window(
        self,
        t_arr: np.ndarray,
        ft_norms: np.ndarray,
        q_deg: np.ndarray,
        q_cmd_deg: np.ndarray,
        duty: np.ndarray,
        current_mA: np.ndarray,
    ) -> None:
        if len(t_arr) < 2:
            return
        self._last_window = (t_arr, ft_norms, q_deg, q_cmd_deg, duty, current_mA)
        sl = slice(self._finger_idx * 4, (self._finger_idx + 1) * 4)
        self._ft_plot.data = (t_arr, ft_norms[:, 0], ft_norms[:, 1], ft_norms[:, 2])
        self._q_plot.data = (
            t_arr,
            *(q_deg[:, sl.start + k] for k in range(4)),
            *(q_cmd_deg[:, sl.start + k] for k in range(4)),
        )
        self._duty_plot.data = (t_arr, *(duty[:, sl.start + k] for k in range(4)))
        self._cur_plot.data = (t_arr, *(current_mA[:, sl.start + k] for k in range(4)))

    def refresh(self) -> None:
        if len(self._t) >= 2:
            t_arr = np.asarray(self._t, dtype=np.float64)
            ft_arr = np.asarray(self._ft, dtype=np.float64)
            q_arr = np.asarray(self._q, dtype=np.float64)
            qc_arr = np.asarray(self._q_cmd, dtype=np.float64)
            d_arr = np.asarray(self._duty, dtype=np.float64)
            c_arr = np.asarray(self._cur, dtype=np.float64)
            self.set_window(t_arr, ft_arr, q_arr, qc_arr, d_arr, c_arr)
        elif self._last_window is not None:
            self.set_window(*self._last_window)


class _SceneBase:
    """Shared 3D scene helpers (meshes, force vectors, force labels, highlights, fixture STL)."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        mount: str,
        fixture_stl: str | Path | None = None,
    ) -> None:
        import mujoco
        import viser

        self._mujoco = mujoco
        self._viser = viser
        self.host = str(host)
        self.port = int(port)
        self.mount = "down" if mount == "down" else "up"
        self.fixture_stl = None if fixture_stl is None else str(fixture_stl)

        self.actual_model = HandModel()
        self.target_model = HandModel()
        self._clearance_model = HandModel()
        self._clearances = [
            self._clearance_model.clearance(f, DEFAULT_HOME_QPOS, margin=0.004) for f in FINGERS
        ]
        self._geoms = _extract_mesh_geoms(self.actual_model)
        self._geom_base_color = {gid: color for gid, _, _, _, color, _ in self._geoms}
        self._geom_finger = {gid: f_idx for gid, _, _, _, _, f_idx in self._geoms}
        self._finger_state = ["normal", "normal", "normal"]

        self.server = viser.ViserServer(host=self.host, port=self.port)
        self.server.gui.configure_theme(dark_mode=False, control_width="medium")
        self._apply_default_camera(clients=False)

        self._actual_handles: dict[int, object] = {}
        self._ghost_handles: dict[int, object] = {}
        self._force_handle = None
        self._force_labels: list[object] = []
        self._show_force_arrows = True
        self._show_force_labels = True
        self._force_scale_mm_per_N = 25.0
        self._highlight_enabled = True
        self._frame_counter = 0
        self._last_slacks = [0.02, 0.02, 0.02]

        self._fixture_handle = None
        self._fixture_verts: np.ndarray | None = None
        self._fixture_faces: np.ndarray | None = None
        self._fixture_scale = 1.0
        self._fixture_offset_mm = np.zeros(3, dtype=float)
        self._fixture_visible = True
        self._fixture_status_md = None

    def _apply_default_camera(self, *, clients: bool = True) -> None:
        pos, look_at = _default_camera_pose(self.mount)
        fov = math.radians(45.0)
        cam = self.server.initial_camera
        cam.position = pos
        cam.look_at = look_at
        cam.up = (0.0, 0.0, 1.0)
        cam.fov = fov
        cam.near = 0.005
        cam.far = 20.0
        if clients:
            for client in self.server.get_clients().values():
                client.camera.position = pos
                client.camera.look_at = look_at
                client.camera.up_direction = (0.0, 0.0, 1.0)
                client.camera.fov = fov

    def _build_base_scene(self, *, with_ghost: bool) -> None:
        self.server.scene.add_grid(
            "/grid",
            width=0.5,
            height=0.5,
            cell_size=0.05,
            cell_thickness=1.0,
            section_size=0.25,
        )
        self.server.scene.add_frame("/origin", axes_length=0.04, axes_radius=0.002)

        for gid, name, verts, faces, color, _ in self._geoms:
            self._actual_handles[gid] = self.server.scene.add_mesh_simple(
                f"/hand/actual/{name}",
                vertices=verts,
                faces=faces,
                color=color,
            )
            if with_ghost:
                self._ghost_handles[gid] = self.server.scene.add_mesh_simple(
                    f"/hand/target/{name}",
                    vertices=verts,
                    faces=faces,
                    color=_GHOST_COLOR,
                    opacity=0.32,
                    visible=False,
                )

        self._force_handle = self.server.scene.add_line_segments(
            "/hand/ft_vectors",
            points=np.zeros((3, 2, 3), dtype=np.float32),
            colors=_FORCE_COLOR,
            thickness=4.0,
            thickness_units="screen",
            visible=False,
        )

        self._force_labels = [
            self.server.scene.add_label(
                f"/hand/ft_label/{FINGERS[f]}",
                text=f"{FINGERS[f]}: 0.00 N",
                position=(0.0, 0.0, 0.0),
                visible=False,
                font_screen_scale=0.85,
                depth_test=False,
            )
            for f in range(3)
        ]

        if self.fixture_stl:
            self.load_fixture(self.fixture_stl)

    def load_fixture(self, path: str | Path) -> str:
        """Load or replace the optional STL/OBJ fixture overlay mesh."""
        verts, faces, default_scale = _load_fixture_mesh(path)
        self._fixture_verts = verts
        self._fixture_faces = faces
        self._fixture_scale = default_scale
        self.fixture_stl = str(path)
        self._refresh_fixture_mesh()
        return f"Loaded `{Path(path).name}` ({len(faces)} faces, scale `{default_scale:g}`)"

    def _refresh_fixture_mesh(self) -> None:
        if self._fixture_verts is None or self._fixture_faces is None:
            return
        scaled = (self._fixture_verts * float(self._fixture_scale)).astype(np.float32)
        pos = tuple(float(v) * 1e-3 for v in self._fixture_offset_mm)
        self._fixture_handle = self.server.scene.add_mesh_simple(
            "/scene/fixture",
            vertices=scaled,
            faces=self._fixture_faces,
            color=_FIXTURE_COLOR,
            opacity=0.65,
            position=pos,
            visible=self._fixture_visible,
        )

    def _add_scene_controls(self) -> None:
        mount_dd = self.server.gui.add_dropdown(
            "Mount orientation",
            options=("down", "up"),
            initial_value=self.mount,
        )
        reset_cam_btn = self.server.gui.add_button("Reset camera")

        @mount_dd.on_update
        def _on_mount(_event) -> None:
            self.mount = str(mount_dd.value)
            self._apply_default_camera(clients=True)

        @reset_cam_btn.on_click
        def _on_reset_cam(_event) -> None:
            self._apply_default_camera(clients=True)

        arrows_cb = self.server.gui.add_checkbox("Show 3D force arrows", initial_value=self._show_force_arrows)
        labels_cb = self.server.gui.add_checkbox("Show 3D force labels", initial_value=self._show_force_labels)
        scale_sl = self.server.gui.add_slider(
            "Force scale (mm/N)", min=5.0, max=60.0, step=1.0, initial_value=self._force_scale_mm_per_N
        )
        hl_cb = self.server.gui.add_checkbox(
            "Highlight limits & clearance", initial_value=self._highlight_enabled
        )

        @arrows_cb.on_update
        def _on_arrows(_event) -> None:
            self._show_force_arrows = bool(arrows_cb.value)
            if self._force_handle is not None:
                self._force_handle.visible = self._show_force_arrows

        @labels_cb.on_update
        def _on_labels(_event) -> None:
            self._show_force_labels = bool(labels_cb.value)
            if not self._show_force_labels:
                for lbl in self._force_labels:
                    lbl.visible = False

        @scale_sl.on_update
        def _on_scale(_event) -> None:
            self._force_scale_mm_per_N = float(scale_sl.value)

        @hl_cb.on_update
        def _on_hl(_event) -> None:
            self._highlight_enabled = bool(hl_cb.value)
            if not self._highlight_enabled:
                self._apply_finger_states(["normal", "normal", "normal"])

        with self.server.gui.add_folder("Fixture STL overlay", expand_by_default=bool(self.fixture_stl)):
            path_in = self.server.gui.add_text("STL path", initial_value=self.fixture_stl or "")
            load_btn = self.server.gui.add_button("Load fixture STL")
            self._fixture_status_md = self.server.gui.add_markdown(
                f"Loaded `{Path(self.fixture_stl).name}`" if self.fixture_stl else "No fixture loaded."
            )
            vis_cb = self.server.gui.add_checkbox("Show fixture", initial_value=self._fixture_visible)
            scale_dd = self.server.gui.add_dropdown(
                "Fixture units",
                options=("m (1.0)", "mm (0.001)"),
                initial_value="mm (0.001)" if self._fixture_scale < 0.1 else "m (1.0)",
            )
            off_x = self.server.gui.add_slider("Fixture X (mm)", min=-200.0, max=200.0, step=1.0, initial_value=0.0)
            off_y = self.server.gui.add_slider("Fixture Y (mm)", min=-200.0, max=200.0, step=1.0, initial_value=0.0)
            off_z = self.server.gui.add_slider("Fixture Z (mm)", min=-200.0, max=350.0, step=1.0, initial_value=0.0)

            @load_btn.on_click
            def _on_load(_event) -> None:
                raw = str(path_in.value).strip()
                if not raw:
                    return
                try:
                    msg = self.load_fixture(raw)
                    scale_dd.value = "mm (0.001)" if self._fixture_scale < 0.1 else "m (1.0)"
                    self._fixture_status_md.content = msg
                except Exception as exc:
                    self._fixture_status_md.content = f"**Load failed:** `{exc}`"

            @vis_cb.on_update
            def _on_vis(_event) -> None:
                self._fixture_visible = bool(vis_cb.value)
                if self._fixture_handle is not None:
                    self._fixture_handle.visible = self._fixture_visible

            @scale_dd.on_update
            def _on_unit(_event) -> None:
                self._fixture_scale = 0.001 if "0.001" in str(scale_dd.value) else 1.0
                self._refresh_fixture_mesh()

            def _update_offset(_event) -> None:
                self._fixture_offset_mm = np.array([float(off_x.value), float(off_y.value), float(off_z.value)])
                if self._fixture_handle is not None:
                    self._fixture_handle.position = tuple(float(v) * 1e-3 for v in self._fixture_offset_mm)

            off_x.on_update(_update_offset)
            off_y.on_update(_update_offset)
            off_z.on_update(_update_offset)

    def _update_meshes(
        self,
        model: HandModel,
        handles: dict[int, object],
        q: np.ndarray,
        *,
        visible: bool = True,
    ) -> None:
        model.pose(q)
        rot_m, trans_m = _mount_transform(self.mount)
        for gid, handle in handles.items():
            handle.visible = visible
            if not visible:
                continue
            p_world = rot_m @ model.data.geom_xpos[gid] + trans_m
            r_world = rot_m @ model.data.geom_xmat[gid].reshape(3, 3)
            handle.position = tuple(float(x) for x in p_world)
            handle.wxyz = tuple(float(x) for x in _xmat_to_wxyz(self._mujoco, r_world.ravel()))

    def _update_force_visuals(self, df: np.ndarray | None) -> None:
        if df is None:
            if self._force_handle is not None:
                self._force_handle.visible = False
            for lbl in self._force_labels:
                lbl.visible = False
            return
        rot_m, trans_m = _mount_transform(self.mount)
        pts = np.zeros((3, 2, 3), dtype=np.float32)
        scale = self._force_scale_mm_per_N * 1e-3
        label_offset = np.array([0.0, 0.0, -0.022 if self.mount == "down" else 0.022], dtype=float)
        for f in range(3):
            sid = int(self.actual_model._tip_ids[f])
            p_tip = rot_m @ self.actual_model.data.site_xpos[sid] + trans_m
            r_tip = rot_m @ self.actual_model.data.site_xmat[sid].reshape(3, 3)
            f_vec = r_tip @ df[f]
            pts[f, 0] = p_tip
            pts[f, 1] = p_tip + np.clip(f_vec * scale, -0.12, 0.12)
            lbl = self._force_labels[f]
            lbl.visible = self._show_force_labels
            if self._show_force_labels:
                norm = float(np.linalg.norm(df[f]))
                lbl.text = f"{FINGERS[f]}: {norm:.2f} N"
                lbl.position = tuple(float(x) for x in (p_tip + label_offset))

        if self._force_handle is not None:
            self._force_handle.points = pts
            self._force_handle.visible = self._show_force_arrows

    def _apply_finger_states(self, states: list[str]) -> None:
        for f in range(3):
            if states[f] == self._finger_state[f]:
                continue
            self._finger_state[f] = states[f]
            for gid, f_idx in self._geom_finger.items():
                if f_idx != f:
                    continue
                handle = self._actual_handles.get(gid)
                if handle is None:
                    continue
                if states[f] == "alert":
                    handle.color = _ALERT_COLOR
                elif states[f] == "warn":
                    handle.color = _WARN_COLOR
                else:
                    handle.color = self._geom_base_color[gid]

    def _update_highlights(
        self,
        q: np.ndarray,
        ft_norms: np.ndarray | None,
        *,
        limit_margin_rad: float,
        max_force_N: float | None,
    ) -> None:
        if not self._highlight_enabled:
            return
        if self._frame_counter % 3 == 0:
            self._last_slacks = [c.slack(q) for c in self._clearances]

        warn_margin = limit_margin_rad + math.radians(5.0)
        states: list[str] = []
        for f in range(3):
            sl = slice(f * 4, (f + 1) * 4)
            near_limit = bool(
                np.any((q[sl] < JOINT_LIMITS[sl, 0] + warn_margin) | (q[sl] > JOINT_LIMITS[sl, 1] - warn_margin))
            )
            close_clearance = self._last_slacks[f] < 0.0
            high_force = bool(max_force_N is not None and ft_norms is not None and ft_norms[f] > 0.8 * max_force_N)
            if close_clearance or high_force:
                states.append("alert")
            elif near_limit:
                states.append("warn")
            else:
                states.append("normal")
        self._apply_finger_states(states)


class TesolloViewer(_SceneBase):
    """Live 3D browser viewer and interactive controller for a `TesolloController`."""

    def __init__(
        self,
        controller: TesolloController,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        control: bool = False,
        mount: str = "down",
        viewer_hz: float = 30.0,
        fixture_stl: str | Path | None = None,
        record_dir: str | Path = "logs",
    ) -> None:
        super().__init__(host=host, port=port, mount=mount, fixture_stl=fixture_stl)
        self.controller = controller
        self.control_enabled = bool(control)
        self.viewer_hz = float(viewer_hz)
        self.record_dir = Path(record_dir)

        self._ft_tare: np.ndarray | None = None
        self._armed = False
        self._armed_max_force_N = controller.max_force_N
        self._last_logged_error: str | None = None
        self._control_mode = "impedance"
        self._syncing_sliders = False
        self._syncing_ik = False
        self._dragging_ik = [False, False, False]
        self._target_q = np.zeros(DOF, dtype=float)
        self._duty_cmd = np.zeros(DOF, dtype=float)
        self._saved_pose: np.ndarray | None = None
        self._ruckig_max_vel = 0.8
        self._stop_requested = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._move_task: asyncio.Task | None = None
        self._recording_active = False
        self._recording_start_t = 0.0
        self._start_mono = 0.0

        self._sliders: list[object] = []
        self._duty_sliders: list[object] = []
        self._ik_handles: list[object] = []
        self._ik_enabled = False
        self._status_md = None
        self._reconnect_btn = None
        self._action_md = None
        self._rec_md = None
        self._enable_cb = None
        self._plots: _TelemetryPlots | None = None
        self._imp_folders: list[object] = []
        self._duty_folder = None

    def _schedule_coro(self, coro) -> asyncio.Task | None:
        if self._loop is None or self._loop.is_closed():
            coro.close()
            return None
        holder: list[asyncio.Task] = []

        def _spawn() -> None:
            holder.append(self._loop.create_task(coro))

        self._loop.call_soon_threadsafe(_spawn)
        return holder[0] if holder else None

    def _cancel_move_task(self) -> None:
        if self._loop is None or self._loop.is_closed():
            return

        def _cancel() -> None:
            if self._move_task is not None and not self._move_task.done():
                self._move_task.cancel()
            self._move_task = None

        self._loop.call_soon_threadsafe(_cancel)

    def _clamp_to_safe_limits(self, q: np.ndarray) -> np.ndarray:
        margin = self.controller.limit_margin_rad + math.radians(0.5)
        return np.clip(np.asarray(q, dtype=float), JOINT_LIMITS[:, 0] + margin, JOINT_LIMITS[:, 1] - margin)

    def _start_preset_move(self, name: str, goal: np.ndarray) -> None:
        if self.controller.error is not None:
            self._set_action_msg(f"Stopped: `{self.controller.error}`")
            return
        goal_arr = self._clamp_to_safe_limits(goal)
        if not self._armed or self._control_mode != "impedance":
            self._target_q = goal_arr.copy()
            self._sync_ui_from_target()
            self._set_action_msg(f"Targets set to **{name}** (arm in `impedance` mode to move hand).")
            return
        if self._loop is None or self._loop.is_closed():
            return
        max_vel = float(self._ruckig_max_vel)

        def _launch() -> None:
            if self._move_task is not None and not self._move_task.done():
                self._move_task.cancel()

            async def _runner() -> None:
                self._set_action_msg(f"Moving to **{name}** (`{max_vel:.2f} rad/s`)...")
                try:
                    await self.controller.move(goal_arr, max_velocity=max_vel)
                    self._target_q = goal_arr.copy()
                    self._sync_ui_from_target()
                    self._set_action_msg(f"Reached **{name}**.")
                except asyncio.CancelledError:
                    self._set_action_msg("Trajectory cancelled.")
                except Exception as exc:
                    self._set_action_msg(f"Move error: `{exc}`")

            self._move_task = self._loop.create_task(_runner())

        self._loop.call_soon_threadsafe(_launch)

    def _set_action_msg(self, text: str) -> None:
        if self._action_md is not None and not self._stop_requested:
            self._action_md.content = text

    def _build_scene(self) -> None:
        self._build_base_scene(with_ghost=self.control_enabled)
        if not self.control_enabled:
            return
        for f_idx, finger in enumerate(FINGERS):
            handle = self.server.scene.add_transform_controls(
                f"/hand/ik_target/{finger}",
                scale=0.032,
                disable_rotations=True,
                visible=False,
            )
            self._ik_handles.append(handle)

            def _make_ik_cb(idx: int, h):
                def _on_update(event) -> None:
                    phase = getattr(event, "phase", None)
                    if phase == "start":
                        self._dragging_ik[idx] = True
                    elif phase == "end":
                        self._dragging_ik[idx] = False
                    if self._syncing_ik or not self._ik_enabled:
                        return
                    self.apply_ik_target(idx, np.asarray(h.position, dtype=float))

                return _on_update

            handle.on_update(_make_ik_cb(f_idx, handle))

    def apply_ik_target(self, finger_idx: int, display_pos: np.ndarray) -> np.ndarray:
        """Solve 3D fingertip IK in display coordinates and update target joints."""
        self._cancel_move_task()
        model_pos = _display_to_model(display_pos, self.mount)
        margin = self.controller.limit_margin_rad + math.radians(1.5)
        q_new = self.target_model.solve_finger_ik(finger_idx, model_pos, self._target_q, margin_rad=margin)
        self._target_q = q_new
        self._sync_ui_from_target(skip_ik_finger=finger_idx)
        if self._armed and self._control_mode == "impedance" and self.controller.error is None:
            self.controller.set_now("q_desired", self._target_q)
        return q_new

    def _build_gui(self) -> None:
        mode_tag = "Interactive control" if self.control_enabled else "Read-only monitor"
        dev_desc = self.controller.device_description or self.controller.transport.name
        self.server.gui.add_markdown(f"**aiotesollo** | {mode_tag}\n\n`{dev_desc}`")
        self._status_md = self.server.gui.add_markdown("Waiting for telemetry...")
        self._reconnect_btn = self.server.gui.add_button("Reconnect / Resume telemetry", visible=False)

        @self._reconnect_btn.on_click
        def _on_reconnect(_event) -> None:
            self._schedule_coro(self._reconnect_controller())

        tabs = self.server.gui.add_tab_group()
        with tabs.add_tab("Control" if self.control_enabled else "Monitor"):
            self._build_control_tab()
        with tabs.add_tab("Plots"):
            self._plots = _TelemetryPlots(self.server, max_samples=160)
        with tabs.add_tab("Record & Scene"):
            self._build_record_and_scene_tab()

    def _build_control_tab(self) -> None:
        if not self.control_enabled:
            tare_btn = self.server.gui.add_button("Zero F/T (software tare)")

            @tare_btn.on_click
            def _on_tare(_event) -> None:
                self._software_tare()

            self._action_md = self.server.gui.add_markdown(
                "Read-only monitor (`dry_run=True`). Restart with `--control` to send commands."
            )
            return

        with self.server.gui.add_folder("Safety & mode (safe start: 0% duty)"):
            self._enable_cb = self.server.gui.add_checkbox("Enable output", initial_value=False)
            estop_btn = self.server.gui.add_button("ZERO DUTY (E-STOP)")
            mode_dd = self.server.gui.add_dropdown(
                "Control mode", options=("impedance", "duty"), initial_value="impedance"
            )
            sync_btn = self.server.gui.add_button("Sync targets to actual")
            reset_init_btn = self.server.gui.add_button("Reset joints (initial pose)")
            reset_open_btn = self.server.gui.add_button("Reset joints (open)")
            duty_cap_sl = self.server.gui.add_slider(
                "max_duty (%)", min=0.0, max=25.0, step=1.0, initial_value=float(self.controller.max_duty)
            )
            init_force = 0.0 if self._armed_max_force_N is None else float(self._armed_max_force_N)
            force_cap_sl = self.server.gui.add_slider(
                "max_force (N, 0=off)", min=0.0, max=25.0, step=0.5, initial_value=min(init_force, 25.0)
            )
            self._action_md = self.server.gui.add_markdown("Disarmed at 0% duty.")

            @self._enable_cb.on_update
            def _on_enable(_event) -> None:
                if bool(self._enable_cb.value):
                    self._arm()
                else:
                    self._disarm()

            @estop_btn.on_click
            def _on_estop(_event) -> None:
                self._disarm()
                self._set_action_msg("E-STOP: disarmed at 0% duty.")

            @mode_dd.on_update
            def _on_mode(_event) -> None:
                self.set_control_mode(str(mode_dd.value))

            @sync_btn.on_click
            def _on_sync(_event) -> None:
                self._sync_sliders_to_actual()

            @reset_init_btn.on_click
            def _on_reset_init(_event) -> None:
                if self.controller.initial_qpos is not None:
                    self._start_preset_move("Initial pose", self.controller.initial_qpos)

            @reset_open_btn.on_click
            def _on_reset_open(_event) -> None:
                self._start_preset_move("Open", PRESET_POSES["Open"])

            @duty_cap_sl.on_update
            def _on_duty_cap(_event) -> None:
                new_cap = float(duty_cap_sl.value)
                cur_fric = self.controller.friction
                if np.any(cur_fric > new_cap):
                    self.controller.friction = np.minimum(cur_fric, new_cap)
                self.controller.max_duty = new_cap
                self._duty_cmd = np.clip(self._duty_cmd, -new_cap, new_cap)
                if self._armed and self._control_mode == "duty" and self.controller.error is None:
                    self.controller.set_now("duty", self._duty_cmd)

            @force_cap_sl.on_update
            def _on_force_cap(_event) -> None:
                val = float(force_cap_sl.value)
                self._armed_max_force_N = None if val <= 0.0 else val
                if self._armed:
                    self.controller.max_force_N = self._armed_max_force_N

        # Feature 1: Ruckig presets & bookmarks
        presets_folder = self.server.gui.add_folder("Ruckig presets & poses", expand_by_default=False)
        self._imp_folders.append(presets_folder)
        with presets_folder:
            vel_sl = self.server.gui.add_slider(
                "Ruckig max_vel (rad/s)", min=0.2, max=2.5, step=0.1, initial_value=self._ruckig_max_vel
            )

            @vel_sl.on_update
            def _on_vel(_event) -> None:
                self._ruckig_max_vel = float(vel_sl.value)

            for preset_name, preset_q in PRESET_POSES.items():
                btn = self.server.gui.add_button(f"Move: {preset_name}")

                def _make_preset_cb(label: str, goal: np.ndarray):
                    def _cb(_event) -> None:
                        self._start_preset_move(label, goal)

                    return _cb

                btn.on_click(_make_preset_cb(preset_name, preset_q))

            save_btn = self.server.gui.add_button("Save current pose")
            recall_btn = self.server.gui.add_button("Move: Saved pose")

            @save_btn.on_click
            def _on_save(_event) -> None:
                st = self.controller.state
                if st is not None:
                    self._saved_pose = st["qpos"].copy()
                    self._set_action_msg("Saved current pose bookmark.")

            @recall_btn.on_click
            def _on_recall(_event) -> None:
                if self._saved_pose is None:
                    self._set_action_msg("No saved pose yet.")
                else:
                    self._start_preset_move("Saved pose", self._saved_pose)

        # Feature 4: 3D fingertip IK toggle
        ik_folder = self.server.gui.add_folder("3D fingertip IK", expand_by_default=False)
        self._imp_folders.append(ik_folder)
        with ik_folder:
            ik_cb = self.server.gui.add_checkbox("Show 3D fingertip IK handles", initial_value=False)

            @ik_cb.on_update
            def _on_ik_toggle(_event) -> None:
                self._ik_enabled = bool(ik_cb.value)
                self._sync_ik_handles_from_target()
                for h in self._ik_handles:
                    h.visible = self._ik_enabled

        # Feature 6: Per-finger gains
        gains_folder = self.server.gui.add_folder("Per-finger gains (kp / kd / friction)", expand_by_default=False)
        self._imp_folders.append(gains_folder)
        with gains_folder:
            kp_sliders: list[object] = []
            kd_sliders: list[object] = []
            fr_sliders: list[object] = []
            for f_idx, finger in enumerate(FINGERS):
                sl = slice(f_idx * 4, (f_idx + 1) * 4)
                kp_sl = self.server.gui.add_slider(
                    f"{finger} kp (%/rad)", min=0.0, max=250.0, step=5.0, initial_value=float(np.mean(self.controller.kp[sl]))
                )
                kd_sl = self.server.gui.add_slider(
                    f"{finger} kd (%*s/rad)", min=0.0, max=20.0, step=0.5, initial_value=float(np.mean(self.controller.kd[sl]))
                )
                fr_sl = self.server.gui.add_slider(
                    f"{finger} friction (%)", min=0.0, max=12.0, step=0.5, initial_value=float(np.mean(self.controller.friction[sl]))
                )
                kp_sliders.append(kp_sl)
                kd_sliders.append(kd_sl)
                fr_sliders.append(fr_sl)

                def _make_gain_cbs(idx: int, s_kp, s_kd, s_fr):
                    def _cb_kp(_event) -> None:
                        self.set_finger_gains(idx, kp=float(s_kp.value))

                    def _cb_kd(_event) -> None:
                        self.set_finger_gains(idx, kd=float(s_kd.value))

                    def _cb_fr(_event) -> None:
                        self.set_finger_gains(idx, friction=float(s_fr.value))

                    return _cb_kp, _cb_kd, _cb_fr

                c_kp, c_kd, c_fr = _make_gain_cbs(f_idx, kp_sl, kd_sl, fr_sl)
                kp_sl.on_update(c_kp)
                kd_sl.on_update(c_kd)
                fr_sl.on_update(c_fr)

            copy_btn = self.server.gui.add_button("Copy F1 gains to F2 & F3")

            @copy_btn.on_click
            def _on_copy(_event) -> None:
                for idx in (1, 2):
                    kp_sliders[idx].value = kp_sliders[0].value
                    kd_sliders[idx].value = kd_sliders[0].value
                    fr_sliders[idx].value = fr_sliders[0].value

        # Per-finger joint target sliders (impedance mode)
        margin_deg = math.degrees(self.controller.limit_margin_rad) + 1.0
        q_init_deg = np.rad2deg(self._target_q)
        for f_idx, finger in enumerate(FINGERS):
            folder = self.server.gui.add_folder(f"{finger} joints (deg)", expand_by_default=(f_idx == 1))
            self._imp_folders.append(folder)
            with folder:
                reset_f_btn = self.server.gui.add_button(f"Reset {finger} to initial")

                def _make_reset_finger_cb(idx: int, label: str):
                    def _cb(_event) -> None:
                        if self.controller.initial_qpos is None:
                            return
                        goal = self._target_q.copy()
                        sl_f = slice(idx * 4, (idx + 1) * 4)
                        goal[sl_f] = self.controller.initial_qpos[sl_f]
                        self._start_preset_move(f"{label} initial", goal)

                    return _cb

                reset_f_btn.on_click(_make_reset_finger_cb(f_idx, finger))

                for slot in range(4):
                    j = f_idx * 4 + slot
                    lo = float(JOINT_LIMITS_DEG[j, 0] + margin_deg)
                    hi = float(JOINT_LIMITS_DEG[j, 1] - margin_deg)
                    init_val = float(np.clip(q_init_deg[j], lo, hi))
                    sl = self.server.gui.add_slider(
                        JOINT_NAMES[j], min=lo, max=hi, step=0.5, initial_value=init_val
                    )
                    self._sliders.append(sl)

                    def _make_joint_cb(joint_idx: int, slider):
                        def _cb(_event) -> None:
                            if self._syncing_sliders:
                                return
                            self._cancel_move_task()
                            self._target_q[joint_idx] = math.radians(float(slider.value))
                            self._sync_ik_handles_from_target()
                            if self._armed and self._control_mode == "impedance" and self.controller.error is None:
                                self.controller.set_now("q_desired", self._target_q)

                        return _cb

                    sl.on_update(_make_joint_cb(j, sl))

        # Feature 6: Direct PWM duty sliders (duty mode)
        self._duty_folder = self.server.gui.add_folder("Direct PWM duty (%)", visible=False)
        with self._duty_folder:
            zero_duty_btn = self.server.gui.add_button("Zero all duty sliders")

            @zero_duty_btn.on_click
            def _on_zero_duties(_event) -> None:
                self._zero_duty_sliders()

            cap = max(1.0, float(self.controller.max_duty))
            for j in range(DOF):
                sl = self.server.gui.add_slider(
                    f"{JOINT_NAMES[j]} duty", min=-cap, max=cap, step=0.5, initial_value=0.0
                )
                self._duty_sliders.append(sl)

                def _make_duty_cb(joint_idx: int, slider):
                    def _cb(_event) -> None:
                        if self._syncing_sliders:
                            return
                        val = float(np.clip(float(slider.value), -self.controller.max_duty, self.controller.max_duty))
                        self._duty_cmd[joint_idx] = val
                        if self._armed and self._control_mode == "duty" and self.controller.error is None:
                            self.controller.set_now("duty", self._duty_cmd)

                    return _cb

                sl.on_update(_make_duty_cb(j, sl))

    def _build_record_and_scene_tab(self) -> None:
        with self.server.gui.add_folder("Recording (.npz)"):
            dur_sl = self.server.gui.add_slider("Max duration (s)", min=10.0, max=300.0, step=10.0, initial_value=120.0)
            start_rec_btn = self.server.gui.add_button("Start recording")
            stop_rec_btn = self.server.gui.add_button("Stop & save .npz")
            self._rec_md = self.server.gui.add_markdown(f"Idle. Files save to `{self.record_dir}`.")

            @start_rec_btn.on_click
            def _on_start_rec(_event) -> None:
                self.start_recording(seconds=float(dur_sl.value))

            @stop_rec_btn.on_click
            def _on_stop_rec(_event) -> None:
                try:
                    path = self.stop_and_save_recording()
                    if self._rec_md is not None:
                        self._rec_md.content = f"Saved `{path}`"
                except Exception as exc:
                    if self._rec_md is not None:
                        self._rec_md.content = f"Not recording (`{exc}`)"

        with self.server.gui.add_folder("F/T zeroing"):
            tare_btn = self.server.gui.add_button("Zero F/T (software tare)")
            hw_zero_btn = self.server.gui.add_button("Zero F/T (hardware)")
            ft_msg = self.server.gui.add_markdown("Software tare zeros plots/vectors; hardware zero updates hand offsets.")

            @tare_btn.on_click
            def _on_tare(_event) -> None:
                self._software_tare()
                ft_msg.content = "Software F/T tare updated."

            @hw_zero_btn.on_click
            def _on_hw_zero(_event) -> None:
                if self.controller.dry_run:
                    ft_msg.content = "Read-only mode (`dry_run=True`): run with `--control` or `aiotesollo zero-ft`."
                    return
                if self.controller.error is not None:
                    ft_msg.content = f"Stopped: `{self.controller.error}`"
                    return

                async def _do_zero() -> None:
                    ft_msg.content = "Sending hardware F/T zero..."
                    try:
                        await self.controller.zero_ft()
                        self._ft_tare = np.zeros((3, 6), dtype=float)
                        ft_msg.content = "Hardware F/T zeroed."
                    except Exception as exc:
                        ft_msg.content = f"Hardware zero failed: `{exc}`"

                self._schedule_coro(_do_zero())

        self._add_scene_controls()

    def set_finger_gains(
        self,
        finger_idx: int,
        *,
        kp: float | None = None,
        kd: float | None = None,
        friction: float | None = None,
    ) -> None:
        sl = slice(finger_idx * 4, (finger_idx + 1) * 4)
        if kp is not None:
            vec = self.controller.kp
            vec[sl] = float(kp)
            self.controller.set_gains(kp=vec)
        if kd is not None:
            vec = self.controller.kd
            vec[sl] = float(kd)
            self.controller.set_gains(kd=vec)
        if friction is not None:
            vec = self.controller.friction
            vec[sl] = min(float(friction), float(self.controller.max_duty))
            self.controller.friction = vec

    def set_control_mode(self, mode: str) -> None:
        if mode not in ("impedance", "duty"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self._cancel_move_task()
        self._control_mode = mode
        self._zero_duty_sliders()
        for folder in self._imp_folders:
            folder.visible = mode == "impedance"
        if self._duty_folder is not None:
            self._duty_folder.visible = mode == "duty"
        if self._armed and self.controller.error is None:
            if mode == "impedance":
                self._sync_sliders_to_actual()
                self.controller.switch("impedance")
                self.controller.set_now("q_desired", self._target_q)
            else:
                self.controller.switch("duty")
                self.controller.set_now("duty", np.zeros(DOF, dtype=float))
        self._set_action_msg(f"Mode: `{mode}` ({'armed' if self._armed else 'disarmed'}).")

    def start_recording(self, *, seconds: float = 120.0) -> None:
        self.controller.start_recording(seconds=seconds)
        self._recording_active = True
        self._recording_start_t = time.monotonic()
        if self._rec_md is not None:
            self._rec_md.content = f"Recording (up to `{seconds:.0f} s`)..."

    def stop_and_save_recording(self, path: str | Path | None = None) -> Path:
        arrays = self.controller.stop_recording()
        self._recording_active = False
        if path is None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = self.record_dir / f"tesollo_{stamp}.npz"
        else:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(arrays)
        payload["mount"] = np.array(self.mount)
        payload["rate_hz"] = np.array(self.controller.rate_hz, dtype=np.float64)
        if self._ft_tare is not None:
            payload["ft_tare"] = self._ft_tare.astype(np.float32)
        np.savez_compressed(out_path, **payload)
        return out_path

    def _software_tare(self) -> None:
        st = self.controller.state
        if st is not None and st["ft"] is not None:
            self._ft_tare = st["ft"].copy()

    async def _reconnect_controller(self) -> None:
        self._disarm()
        self._set_action_msg("Reconnecting controller...")
        try:
            await self.controller.stop()
            self.controller.max_force_N = None
            await self.controller.start()
            st = self.controller.state
            if st is not None:
                self._target_q = st["qpos"].copy()
                self._ft_tare = None if st["ft"] is None else st["ft"].copy()
                self._sync_ui_from_target()
            if self.control_enabled:
                self.controller.switch("duty")
                self.controller.set_now("duty", np.zeros(DOF, dtype=float))
            self._last_logged_error = None
            if self._reconnect_btn is not None:
                self._reconnect_btn.visible = False
            self._set_action_msg("Reconnected (disarmed at 0% duty).")
        except Exception as exc:
            self._set_action_msg(f"Reconnect failed: `{exc}`")

    def _arm(self) -> None:
        if self.controller.error is not None:
            if self._enable_cb is not None:
                self._enable_cb.value = False
            self._set_action_msg(f"Cannot arm: `{self.controller.error}`")
            return
        self._zero_duty_sliders()
        # Re-baseline F/T to current unloaded reading before enabling force guard.
        st = self.controller.state
        if st is not None and st["ft"] is not None:
            self.controller._ft_baseline = st["ft"].copy()
        self.controller.max_force_N = self._armed_max_force_N
        if self._control_mode == "impedance":
            self._sync_sliders_to_actual()
            self.controller.switch("impedance")
            self.controller.set_now("q_desired", self._target_q)
        else:
            self.controller.switch("duty")
            self.controller.set_now("duty", np.zeros(DOF, dtype=float))
        self._armed = True
        self._set_action_msg(f"Armed (`{self._control_mode}`, cap `{self.controller.max_duty:.0f}%`).")

    def _disarm(self) -> None:
        self._cancel_move_task()
        self._armed = False
        self.controller.max_force_N = None
        self._zero_duty_sliders()
        if self._enable_cb is not None and self._enable_cb.value:
            self._enable_cb.value = False
        if self.controller.state is not None and self.controller.error is None:
            self.controller.switch("duty")
            self.controller.set_now("duty", np.zeros(DOF, dtype=float))

    def _zero_duty_sliders(self) -> None:
        self._duty_cmd = np.zeros(DOF, dtype=float)
        self._syncing_sliders = True
        try:
            for sl in self._duty_sliders:
                sl.value = 0.0
        finally:
            self._syncing_sliders = False
        if self._armed and self._control_mode == "duty" and self.controller.error is None:
            self.controller.set_now("duty", self._duty_cmd)

    def _sync_ui_from_target(self, *, skip_ik_finger: int | None = None) -> None:
        q_deg = np.rad2deg(self._target_q)
        self._syncing_sliders = True
        try:
            for j, sl in enumerate(self._sliders):
                sl.value = float(np.clip(q_deg[j], sl.min, sl.max))
        finally:
            self._syncing_sliders = False
        self._sync_ik_handles_from_target(skip_finger=skip_ik_finger)

    def _sync_ik_handles_from_target(self, *, skip_finger: int | None = None) -> None:
        if not self._ik_handles:
            return
        tips_model = self.target_model.tip_positions(self._target_q)
        rot_m, trans_m = _mount_transform(self.mount)
        self._syncing_ik = True
        try:
            for f in range(3):
                if f == skip_finger or self._dragging_ik[f]:
                    continue
                p_disp = rot_m @ tips_model[f] + trans_m
                self._ik_handles[f].position = tuple(float(x) for x in p_disp)
        finally:
            self._syncing_ik = False

    def _sync_sliders_to_actual(self) -> None:
        st = self.controller.state
        if st is None:
            return
        self._cancel_move_task()
        self._target_q = st["qpos"].copy()
        self._sync_ui_from_target()
        if self._armed and self._control_mode == "impedance" and self.controller.error is None:
            self.controller.set_now("q_desired", self._target_q)

    def _update_status_text(self, st: dict, ft_norms: np.ndarray | None) -> None:
        if self._status_md is None:
            return
        q_deg = np.rad2deg(st["qpos"])
        max_t = float(np.max(st["temp_C"]))
        max_i = float(np.max(np.abs(st["current_mA"])))
        max_u = float(np.max(np.abs(st["duty"])))
        if ft_norms is not None:
            ft_line = f"`|dF|`: F1 `{ft_norms[0]:.2f}` / F2 `{ft_norms[1]:.2f}` / F3 `{ft_norms[2]:.2f}` N"
        else:
            ft_line = "`F/T`: unavailable"
        rec_tag = ""
        if self._recording_active:
            rec_tag = f" | **REC** `{time.monotonic() - self._recording_start_t:.1f}s`"
        err_line = f"\n\n**STOPPED:** `{self.controller.error}`" if self.controller.error else ""
        self._status_md.content = (
            f"Ticks `{self.controller.stats['ticks']}` | Overruns `{self.controller.stats['overruns']}` | "
            f"Max duty `{max_u:.1f}%`{rec_tag}\n\n"
            f"Temp `{max_t:.1f} C` | Current `{max_i:.0f} mA`\n\n"
            f"{ft_line}\n\n"
            f"F1 `{np.round(q_deg[:4], 1).tolist()}`  \n"
            f"F2 `{np.round(q_deg[4:8], 1).tolist()}`  \n"
            f"F3 `{np.round(q_deg[8:], 1).tolist()}`"
            f"{err_line}"
        )

    def step_once(self) -> None:
        """Push one frame of controller state into the 3D scene, plots, and sidebar."""
        st = self.controller.state
        if st is None:
            return

        if self.controller.error is not None and self.controller.error != self._last_logged_error:
            self._last_logged_error = self.controller.error
            self._armed = False
            if self._enable_cb is not None and self._enable_cb.value:
                self._enable_cb.value = False
            if self._reconnect_btn is not None:
                self._reconnect_btn.visible = True
            print(f"[aiotesollo view] controller stopped: {self.controller.error}", flush=True)

        # Keep ghost hand and UI synced while a Ruckig preset move is running.
        if self._move_task is not None and not self._move_task.done() and self.controller.q_desired is not None:
            self._target_q = self.controller.q_desired.copy()
            self._sync_ui_from_target()

        self._update_meshes(self.actual_model, self._actual_handles, st["qpos"], visible=True)
        if self.control_enabled:
            show_ghost = self._armed and self._control_mode == "impedance"
            self._update_meshes(self.target_model, self._ghost_handles, self._target_q, visible=show_ghost)

        df = None
        ft_norms = None
        if st["ft"] is not None:
            df = st["ft"][:, :3] if self._ft_tare is None else (st["ft"][:, :3] - self._ft_tare[:, :3])
            ft_norms = np.linalg.norm(df, axis=1)

        self._update_force_visuals(df)
        self._update_highlights(
            st["qpos"],
            ft_norms,
            limit_margin_rad=self.controller.limit_margin_rad,
            max_force_N=self.controller.max_force_N,
        )
        self._update_status_text(st, ft_norms)

        if self._plots is not None:
            t_rel = time.monotonic() - self._start_mono
            q_cmd = self.controller.q_desired if self.controller.q_desired is not None else st["qpos"]
            self._plots.append(
                t_rel,
                np.zeros(3) if ft_norms is None else ft_norms,
                np.rad2deg(st["qpos"]),
                np.rad2deg(q_cmd),
                st["duty"],
                st["current_mA"],
            )
            if self._frame_counter % 2 == 0:
                self._plots.refresh()

        self._frame_counter += 1

    async def run(self, *, duration_s: float | None = None) -> None:
        """Start the controller and stream telemetry into the browser until interrupted."""
        self._loop = asyncio.get_running_loop()
        # Start with force trip disabled while disarmed so passive hand manipulation stays live.
        self.controller.max_force_N = None
        await self.controller.start()
        try:
            st = self.controller.state
            assert st is not None
            self._target_q = st["qpos"].copy()
            self._ft_tare = None if st["ft"] is None else st["ft"].copy()
            if self.control_enabled:
                self.controller.switch("duty")
                self.controller.set_now("duty", np.zeros(DOF, dtype=float))

            self._start_mono = time.monotonic()
            self._build_scene()
            self._build_gui()
            self._sync_ik_handles_from_target()
            self.step_once()

            period = 1.0 / self.viewer_hz
            t0 = time.monotonic()
            while not self._stop_requested:
                self.step_once()
                if duration_s is not None and (time.monotonic() - t0) >= duration_s:
                    break
                await asyncio.sleep(period)
        finally:
            self._stop_requested = True
            if self._move_task is not None and not self._move_task.done():
                self._move_task.cancel()
                try:
                    await self._move_task
                except asyncio.CancelledError:
                    pass
                self._move_task = None
            try:
                self.server.stop()
            finally:
                await self.controller.stop()


class TesolloReplayViewer(_SceneBase):
    """Offline 3D browser replay viewer for recordings saved as `.npz`."""

    def __init__(
        self,
        npz_path: str | Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        mount: str | None = None,
        viewer_hz: float = 30.0,
        fixture_stl: str | Path | None = None,
    ) -> None:
        self.npz_path = Path(npz_path)
        data = np.load(self.npz_path, allow_pickle=False)
        self.q = np.asarray(data["q"], dtype=np.float64)
        if len(self.q) == 0:
            raise ValueError(f"Recording {self.npz_path} has 0 frames")
        self.q_cmd = np.asarray(data["q_cmd"], dtype=np.float64) if "q_cmd" in data else self.q.copy()
        self.duty = np.asarray(data["duty_cmd"], dtype=np.float64) if "duty_cmd" in data else np.zeros_like(self.q)
        self.current_mA = (
            np.asarray(data["current_mA"], dtype=np.float64) if "current_mA" in data else np.zeros_like(self.q)
        )
        self.temp_C = np.asarray(data["temp_C"], dtype=np.float64) if "temp_C" in data else np.zeros_like(self.q)
        self.ft = np.asarray(data["ft"], dtype=np.float64) if "ft" in data else None
        self.ft_tare = np.asarray(data["ft_tare"], dtype=np.float64) if "ft_tare" in data else None
        if self.ft is not None and self.ft_tare is None and not np.all(np.isnan(self.ft)):
            self.ft_tare = self.ft[0].copy()

        if "tick_ns" in data and len(data["tick_ns"]) == len(self.q):
            t_ns = np.asarray(data["tick_ns"], dtype=np.int64)
            self.t_s = (t_ns - t_ns[0]) * 1e-9
        else:
            rate = float(data["rate_hz"]) if "rate_hz" in data else 200.0
            self.t_s = np.arange(len(self.q), dtype=np.float64) / rate

        saved_mount = str(data["mount"].item()) if "mount" in data else "down"
        resolved_mount = saved_mount if mount is None else mount

        super().__init__(host=host, port=port, mount=resolved_mount, fixture_stl=fixture_stl)
        self.viewer_hz = float(viewer_hz)
        self.playing = True
        self.speed = 1.0
        self.show_ghost = True
        self.cursor_t = 0.0
        self._syncing_scrubber = False
        self._stop_requested = False

        self._scrubber = None
        self._play_cb = None
        self._status_md = None
        self._plots: _TelemetryPlots | None = None

        self._ft_norms = np.zeros((len(self.q), 3), dtype=np.float64)
        self._df_all: np.ndarray | None = None
        if self.ft is not None and not np.all(np.isnan(self.ft)):
            base = np.zeros((3, 3), dtype=np.float64) if self.ft_tare is None else self.ft_tare[:, :3]
            self._df_all = np.nan_to_num(self.ft[:, :, :3] - base[None, :, :], nan=0.0)
            self._ft_norms = np.linalg.norm(self._df_all, axis=2)
        self._q_deg = np.rad2deg(self.q)
        self._q_cmd_deg = np.rad2deg(self.q_cmd)

    @property
    def duration_s(self) -> float:
        return float(self.t_s[-1]) if len(self.t_s) > 1 else 0.0

    def _build_gui(self) -> None:
        self.server.gui.add_markdown(
            f"**aiotesollo** | Offline replay\n\n`{self.npz_path.name}` ({len(self.q)} ticks, {self.duration_s:.2f} s)"
        )
        self._status_md = self.server.gui.add_markdown("Loading replay...")

        tabs = self.server.gui.add_tab_group()
        with tabs.add_tab("Replay"):
            self._play_cb = self.server.gui.add_checkbox("Playing", initial_value=self.playing)
            speed_dd = self.server.gui.add_dropdown(
                "Speed", options=("0.25x", "0.5x", "1.0x", "2.0x"), initial_value="1.0x"
            )
            max_t = max(self.duration_s, 1e-3)
            self._scrubber = self.server.gui.add_slider(
                "Time (s)", min=0.0, max=max_t, step=max(max_t / 500.0, 0.005), initial_value=0.0
            )
            ghost_cb = self.server.gui.add_checkbox("Show commanded ghost", initial_value=self.show_ghost)

            @self._play_cb.on_update
            def _on_play(_event) -> None:
                self.playing = bool(self._play_cb.value)

            @speed_dd.on_update
            def _on_speed(_event) -> None:
                self.speed = float(str(speed_dd.value).rstrip("x"))

            @self._scrubber.on_update
            def _on_scrub(_event) -> None:
                if self._syncing_scrubber:
                    return
                self.cursor_t = float(self._scrubber.value)

            @ghost_cb.on_update
            def _on_ghost(_event) -> None:
                self.show_ghost = bool(ghost_cb.value)

        with tabs.add_tab("Plots"):
            self._plots = _TelemetryPlots(self.server, max_samples=240)
        with tabs.add_tab("Scene"):
            self._add_scene_controls()

    def step_once(self, dt_s: float = 0.0) -> int:
        if self.playing and self.duration_s > 0.0 and dt_s > 0.0:
            self.cursor_t = (self.cursor_t + dt_s * self.speed) % self.duration_s
            if self._scrubber is not None:
                self._syncing_scrubber = True
                try:
                    self._scrubber.value = float(self.cursor_t)
                finally:
                    self._syncing_scrubber = False

        idx = int(np.searchsorted(self.t_s, self.cursor_t, side="right")) - 1
        idx = int(np.clip(idx, 0, len(self.q) - 1))

        self._update_meshes(self.actual_model, self._actual_handles, self.q[idx], visible=True)
        self._update_meshes(self.target_model, self._ghost_handles, self.q_cmd[idx], visible=self.show_ghost)

        df = None if self._df_all is None else self._df_all[idx]
        ft_norms = None if self._df_all is None else self._ft_norms[idx]
        self._update_force_visuals(df)
        self._update_highlights(self.q[idx], ft_norms, limit_margin_rad=math.radians(5.0), max_force_N=None)

        if self._status_md is not None:
            q_deg = self._q_deg[idx]
            max_u = float(np.max(np.abs(self.duty[idx])))
            max_i = float(np.max(np.abs(self.current_mA[idx])))
            max_t = float(np.max(self.temp_C[idx]))
            ft_line = (
                f"`|dF|`: F1 `{ft_norms[0]:.2f}` / F2 `{ft_norms[1]:.2f}` / F3 `{ft_norms[2]:.2f}` N"
                if ft_norms is not None
                else "`F/T`: unavailable"
            )
            self._status_md.content = (
                f"Frame `{idx + 1}/{len(self.q)}` | t `{self.t_s[idx]:.2f} / {self.duration_s:.2f} s` | "
                f"Max duty `{max_u:.1f}%`\n\n"
                f"Temp `{max_t:.1f} C` | Current `{max_i:.0f} mA`\n\n"
                f"{ft_line}\n\n"
                f"F1 `{np.round(q_deg[:4], 1).tolist()}`  \n"
                f"F2 `{np.round(q_deg[4:8], 1).tolist()}`  \n"
                f"F3 `{np.round(q_deg[8:], 1).tolist()}`"
            )

        if self._plots is not None and self._frame_counter % 2 == 0:
            win_start = int(np.searchsorted(self.t_s, max(0.0, self.t_s[idx] - 8.0), side="left"))
            sl = slice(win_start, idx + 1)
            n = sl.stop - sl.start
            stride = max(1, n // 200)
            s_idx = slice(sl.start, sl.stop, stride)
            self._plots.set_window(
                self.t_s[s_idx],
                self._ft_norms[s_idx],
                self._q_deg[s_idx],
                self._q_cmd_deg[s_idx],
                self.duty[s_idx],
                self.current_mA[s_idx],
            )

        self._frame_counter += 1
        return idx

    async def run(self, *, duration_s: float | None = None) -> None:
        self._build_base_scene(with_ghost=True)
        self._build_gui()
        self.step_once(0.0)
        period = 1.0 / self.viewer_hz
        t0 = time.monotonic()
        last = t0
        try:
            while not self._stop_requested:
                now = time.monotonic()
                self.step_once(now - last)
                last = now
                if duration_s is not None and (now - t0) >= duration_s:
                    break
                await asyncio.sleep(period)
        finally:
            self.server.stop()


def run_viewer(
    target: str | None = None,
    *,
    port_tcp: int | None = None,
    interface: str | None = "auto",
    http_port: int = 8080,
    host: str = "127.0.0.1",
    control: bool = False,
    mount: str | None = None,
    max_duty: float = 18.0,
    max_force_N: float | None = 10.0,
    rate_hz: float = 200.0,
    duration_s: float | None = None,
    fixture_stl: str | Path | None = None,
    record_dir: str | Path = "logs",
    replay: str | Path | None = None,
) -> int:
    """Entry point for `aiotesollo view` (live controller or offline `--replay`)."""
    if replay is not None:
        viewer = TesolloReplayViewer(
            replay,
            host=host,
            port=http_port,
            mount=mount,
            fixture_stl=fixture_stl,
        )
        actual_port = viewer.server.get_port()
        print(f"Replay open at http://{host}:{actual_port} (Ctrl+C to stop).", flush=True)
        try:
            asyncio.run(viewer.run(duration_s=duration_s))
        except KeyboardInterrupt:
            print()
        return 0

    use_dry_run = (not control) and (not is_mujoco_target(target))
    controller = TesolloController(
        target,
        port=port_tcp,
        interface=interface,
        max_duty=max_duty,
        max_force_N=max_force_N if control else None,
        rate_hz=rate_hz,
        dry_run=use_dry_run,
    )
    viewer = TesolloViewer(
        controller,
        host=host,
        port=http_port,
        control=control,
        mount="down" if mount is None else mount,
        fixture_stl=fixture_stl,
        record_dir=record_dir,
    )
    actual_port = viewer.server.get_port()
    print(f"Open http://{host}:{actual_port} in your browser (Ctrl+C to stop).", flush=True)
    try:
        asyncio.run(viewer.run(duration_s=duration_s))
    except KeyboardInterrupt:
        print()
    return 0
