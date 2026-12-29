"""Minimal live 3D browser viewer for Tesollo DG-3F-M (`aiotesollo view`).

Powered by `viser` and the bundled MuJoCo model (`pip install "aiotesollo[viewer]"`).
Runs read-only (`dry_run=True`, zero motor commands) by default; pass `control=True`
(CLI `--control`) to enable disarmed-at-0% joint sliders, Reset/Home moves, and an
immediate Zero-Duty E-Stop button.
"""
from __future__ import annotations

import asyncio
import math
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
_FORCE_COLOR = (210, 72, 54)


def _geom_color(name: str) -> tuple[int, int, int]:
    if name.startswith(("l_dg_base", "l_dg_mount")):
        return _BASE_COLOR
    if "_tip" in name:
        return _TIP_COLOR
    return _LINK_COLOR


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
        finger = 0 if name.startswith("l_dg_1_") else 1 if name.startswith("l_dg_2_") else 2 if name.startswith("l_dg_3_") else None
        out.append((gid, name, verts, faces, _geom_color(name), finger))
    return out


def _xmat_to_wxyz(mujoco_mod, xmat_flat: np.ndarray) -> np.ndarray:
    quat = np.empty(4, dtype=np.float64)
    mujoco_mod.mju_mat2Quat(quat, xmat_flat)
    return quat


def _mount_transform(mount: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, t)` mapping model-up coordinates into display coordinates."""
    if mount == "down":
        return np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 0.30], dtype=float)
    return np.eye(3, dtype=float), np.zeros(3, dtype=float)


def _default_camera_pose(mount: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return `(position, look_at)` framing the DG-3F-M hand cleanly at ~0.41 m."""
    if mount == "down":
        return (0.30, -0.26, 0.22), (0.0, 0.0, 0.13)
    return (0.30, -0.26, 0.27), (0.0, 0.0, 0.16)


class TesolloViewer:
    """Minimal live 3D Viser monitor and optional joint slider controller."""

    def __init__(
        self,
        controller: TesolloController,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        control: bool = False,
        mount: str = "down",
        viewer_hz: float = 30.0,
    ) -> None:
        import mujoco
        import viser

        self._mujoco = mujoco
        self.controller = controller
        self.control = bool(control)
        self.mount = mount
        self.viewer_hz = float(viewer_hz)
        self._rot, self._trans = _mount_transform(mount)
        self.hand_model = HandModel()
        self.server = viser.ViserServer(host=host, port=int(port), verbose=False)

        self._armed = False
        self._armed_max_force_N = controller.max_force_N
        if self.control:
            # Never trip F/T guard while disarmed and being backdriven by hand.
            controller.max_force_N = None
        self._target_q = np.zeros(DOF, dtype=float)
        self._ft_baseline: np.ndarray | None = None
        self._syncing_sliders = False
        self._stop_requested = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._move_task: asyncio.Task | None = None

        self._mesh_handles: list[tuple[int, object]] = []
        self._force_handles: list[object] = []
        self._sliders: list[object] = []
        self._enable_cb = None
        self._status_md = None

    def _build_scene(self) -> None:
        pos, look = _default_camera_pose(self.mount)
        self.server.initial_camera.position = pos
        self.server.initial_camera.look_at = look
        self.server.initial_camera.fov = math.radians(45.0)
        self.server.scene.add_grid("/ground", width=0.6, height=0.6, cell_size=0.05)

        for gid, name, verts, faces, color, _ in _extract_mesh_geoms(self.hand_model):
            h = self.server.scene.add_mesh_simple(f"/hand/{name}", vertices=verts, faces=faces, color=color)
            self._mesh_handles.append((gid, h))

        zero_seg = np.zeros((1, 2, 3), dtype=np.float32)
        for f_name in FINGERS:
            h = self.server.scene.add_line_segments(
                f"/forces/{f_name}",
                points=zero_seg,
                colors=_FORCE_COLOR,
                thickness=3.5,
                thickness_units="screen",
            )
            self._force_handles.append(h)

    def _arm(self) -> None:
        st = self.controller.state
        if st is None or self.controller.error is not None:
            return
        self._target_q = st["qpos"].copy()
        self.controller.q_desired = self._target_q.copy()
        self.controller.qd_desired = np.zeros(DOF, dtype=float)
        self.controller.max_force_N = self._armed_max_force_N
        self.controller.switch("impedance")
        self._armed = True
        self._sync_sliders_to(self._target_q)

    def _disarm(self) -> None:
        self._armed = False
        self._cancel_move()
        self.controller.max_force_N = None
        if self.controller.error is None and not self.controller._shut_down:
            self.controller.switch("duty")
            self.controller.duty = np.zeros(DOF, dtype=float)
        if self._enable_cb is not None and self._enable_cb.value:
            self._enable_cb.value = False

    def _cancel_move(self) -> None:
        if self._move_task is not None and not self._move_task.done():
            self._move_task.cancel()
        self._move_task = None

    def _start_move(self, goal: np.ndarray) -> None:
        if not self._armed or self._loop is None:
            return
        self._cancel_move()
        clipped = np.clip(goal, JOINT_LIMITS[:, 0] + 0.09, JOINT_LIMITS[:, 1] - 0.09)
        self._target_q = clipped.copy()
        self._sync_sliders_to(clipped)

        async def _go():
            try:
                await self.controller.move(clipped)
            except (asyncio.CancelledError, RuntimeError):
                pass

        self._move_task = self._loop.create_task(_go())

    def _sync_sliders_to(self, q_rad: np.ndarray) -> None:
        self._syncing_sliders = True
        try:
            q_deg = np.rad2deg(q_rad)
            for idx, sl in enumerate(self._sliders):
                sl.value = float(np.clip(q_deg[idx], JOINT_LIMITS_DEG[idx, 0], JOINT_LIMITS_DEG[idx, 1]))
        finally:
            self._syncing_sliders = False

    def _build_gui(self) -> None:
        with self.server.gui.add_folder("Status"):
            self._status_md = self.server.gui.add_markdown("Connecting...")
            btn_zero_ft = self.server.gui.add_button("Zero F/T")
            btn_reconnect = self.server.gui.add_button("Reconnect")

            @btn_zero_ft.on_click
            def _on_zero_ft(_) -> None:
                st = self.controller.state
                if st is not None and st["ft"] is not None:
                    self._ft_baseline = st["ft"].copy()
                if self._loop is not None and self.controller.error is None:
                    self._loop.create_task(self.controller.zero_ft())

            @btn_reconnect.on_click
            def _on_reconnect(_) -> None:
                if self._loop is None:
                    return

                async def _reconn():
                    self._disarm()
                    try:
                        await self.controller.stop()
                    except Exception:
                        pass
                    await self.controller.start()
                    if self.control:
                        self.controller.switch("duty")
                        self.controller.duty = np.zeros(DOF, dtype=float)
                    if self.controller.state is not None and self.controller.state["ft"] is not None:
                        self._ft_baseline = self.controller.state["ft"].copy()

                self._loop.create_task(_reconn())

        if not self.control:
            return

        with self.server.gui.add_folder("Control"):
            self._enable_cb = self.server.gui.add_checkbox("Enable control", initial_value=False)
            btn_estop = self.server.gui.add_button("Zero-Duty E-Stop", color="red")
            btn_reset = self.server.gui.add_button("Reset joints (initial)")
            btn_home = self.server.gui.add_button("Move to neutral")

            @self._enable_cb.on_update
            def _on_enable(_) -> None:
                if self._enable_cb.value:
                    self._arm()
                else:
                    self._disarm()

            @btn_estop.on_click
            def _on_estop(_) -> None:
                self._disarm()

            @btn_reset.on_click
            def _on_reset(_) -> None:
                if self.controller.initial_qpos is not None:
                    self._start_move(self.controller.initial_qpos)

            @btn_home.on_click
            def _on_home(_) -> None:
                self._start_move(DEFAULT_HOME_QPOS)

        for f_idx, f_name in enumerate(FINGERS):
            with self.server.gui.add_folder(f_name, expand_by_default=(f_idx == 0)):
                for j_off in range(4):
                    idx = f_idx * 4 + j_off
                    lo, hi = float(JOINT_LIMITS_DEG[idx, 0]), float(JOINT_LIMITS_DEG[idx, 1])
                    val = float(np.clip(np.rad2deg(self._target_q[idx]), lo, hi))
                    sl = self.server.gui.add_slider(JOINT_NAMES[idx], min=lo, max=hi, step=0.5, initial_value=val)

                    def _make_cb(joint_idx: int, handle):
                        def _cb(_) -> None:
                            if self._syncing_sliders or not self._armed:
                                return
                            self._cancel_move()
                            self._target_q[joint_idx] = math.radians(float(handle.value))
                            self.controller.q_desired = self._target_q.copy()

                        return _cb

                    sl.on_update(_make_cb(idx, sl))
                    self._sliders.append(sl)

    def step_once(self) -> None:
        st = self.controller.state
        if st is None:
            return
        q = st["qpos"]
        self.hand_model.pose(q)
        for gid, h in self._mesh_handles:
            pos = self._rot @ self.hand_model.data.geom_xpos[gid] + self._trans
            mat = self._rot @ self.hand_model.data.geom_xmat[gid].reshape(3, 3)
            h.position = tuple(float(x) for x in pos)
            h.wxyz = tuple(float(x) for x in _xmat_to_wxyz(self._mujoco, mat.reshape(9)))

        ft_summary = "n/a"
        if st["ft"] is not None:
            if self._ft_baseline is None:
                self._ft_baseline = st["ft"].copy()
            df = st["ft"][:, :3] - self._ft_baseline[:, :3]
            tips = self.hand_model.tip_positions()
            norms = np.linalg.norm(df, axis=1)
            ft_summary = " ".join(f"{FINGERS[i]}={norms[i]:.2f}N" for i in range(3))
            for i, h in enumerate(self._force_handles):
                p0 = self._rot @ tips[i] + self._trans
                p1 = p0 + self._rot @ (df[i] * 0.015)
                h.points = np.array([[p0, p1]], dtype=np.float32)

        if self.control and not self._armed and self._sliders:
            self._sync_sliders_to(q)

        if self._status_md is not None:
            err = self.controller.error
            mode = "FAULT" if err else ("ARMED" if self._armed else ("DISARMED" if self.control else "READ-ONLY"))
            max_t = float(np.max(st["temp_C"]))
            max_c = float(np.max(st["current_mA"]))
            lines = [
                f"**State:** {mode} | **Ticks:** {self.controller.stats['ticks']}",
                f"**|dF|:** {ft_summary}",
                f"**Peak:** {max_t:.1f} C, {max_c:.0f} mA",
            ]
            if err:
                lines.append(f"**Error:** `{err}`")
            self._status_md.content = "  \n".join(lines)

    async def run(self, *, duration_s: float | None = None) -> None:
        self._loop = asyncio.get_running_loop()
        await self.controller.start()
        try:
            if self.control:
                self.controller.switch("duty")
                self.controller.duty = np.zeros(DOF, dtype=float)
            self._target_q = self.controller.state["qpos"].copy()
            if self.controller.state["ft"] is not None:
                self._ft_baseline = self.controller.state["ft"].copy()
            self._build_scene()
            self._build_gui()
            period = 1.0 / self.viewer_hz
            t0 = time.monotonic()
            while not self._stop_requested:
                self.step_once()
                if duration_s is not None and (time.monotonic() - t0) >= duration_s:
                    break
                await asyncio.sleep(period)
        finally:
            self._disarm()
            self.server.stop()
            await self.controller.stop()


def run_viewer(
    target: str | None = None,
    *,
    port_tcp: int | None = None,
    interface: str | None = "auto",
    http_port: int = 8080,
    host: str = "127.0.0.1",
    control: bool = False,
    mount: str = "down",
    max_duty: float = 18.0,
    max_force_N: float | None = 10.0,
    rate_hz: float = 200.0,
    duration_s: float | None = None,
) -> int:
    """Entry point for `aiotesollo view`."""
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
    viewer = TesolloViewer(controller, host=host, port=http_port, control=control, mount=mount)
    actual_port = viewer.server.get_port()
    print(f"Open http://{host}:{actual_port} in your browser (Ctrl+C to stop).", flush=True)
    try:
        asyncio.run(viewer.run(duration_s=duration_s))
    except KeyboardInterrupt:
        print()
    return 0
