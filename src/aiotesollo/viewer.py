"""Live browser 3D viewer and optional interactive slider controller for Tesollo DG-3F-M.

Powered by `viser` and the bundled MuJoCo model (`pip install "aiotesollo[viewer]"`).
Runs read-only (`dry_run=True`, zero motor commands) by default; pass `control=True`
(CLI `--control`) to enable interactive impedance sliders with an explicit Enable
toggle and immediate Zero-Duty E-Stop button.
"""
from __future__ import annotations

import asyncio
import math
import time

import numpy as np

from .controller import TesolloController
from .hand import DOF, FINGERS, JOINT_LIMITS_DEG, JOINT_NAMES, is_mujoco_target
from .model import HandModel

_BASE_COLOR = (58, 66, 76)
_LINK_COLOR = (196, 204, 214)
_TIP_COLOR = (74, 82, 92)
_GHOST_COLOR = (242, 168, 146)
_FORCE_COLOR = (230, 88, 66)


def _geom_color(name: str) -> tuple[int, int, int]:
    if name.startswith(("l_dg_base", "l_dg_mount")):
        return _BASE_COLOR
    if "_tip" in name:
        return _TIP_COLOR
    return _LINK_COLOR


def _extract_mesh_geoms(hand_model: HandModel) -> list[tuple[int, str, np.ndarray, np.ndarray, tuple[int, int, int]]]:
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
        out.append((gid, name, verts, faces, _geom_color(name)))
    return out


def _xmat_to_wxyz(mujoco_mod, xmat_flat: np.ndarray) -> np.ndarray:
    quat = np.empty(4, dtype=np.float64)
    mujoco_mod.mju_mat2Quat(quat, xmat_flat)
    return quat


def _mount_transform(mount: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, t)` mapping model-up coordinates into display coordinates."""
    if mount == "down":
        # Rotate 180 deg around X and lift so fingers hang down above the grid.
        rot = np.diag([1.0, -1.0, -1.0])
        trans = np.array([0.0, 0.0, 0.30], dtype=float)
        return rot, trans
    return np.eye(3, dtype=float), np.zeros(3, dtype=float)


class TesolloViewer:
    """Live 3D browser viewer for a `TesolloController` (hardware or MuJoCo)."""

    def __init__(
        self,
        controller: TesolloController,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        control: bool = False,
        mount: str = "up",
        viewer_hz: float = 30.0,
    ) -> None:
        import mujoco
        import viser

        self._mujoco = mujoco
        self._viser = viser
        self.controller = controller
        self.host = str(host)
        self.port = int(port)
        self.control_enabled = bool(control)
        self.mount = "down" if mount == "down" else "up"
        self.viewer_hz = float(viewer_hz)

        self.actual_model = HandModel()
        self.target_model = HandModel()
        self._geoms = _extract_mesh_geoms(self.actual_model)
        self._ft_tare: np.ndarray | None = None
        self._armed = False
        self._syncing_sliders = False
        self._target_q = np.zeros(DOF, dtype=float)
        self._stop_requested = False

        self.server = viser.ViserServer(host=self.host, port=self.port)
        self.server.gui.configure_theme(dark_mode=False, control_width="medium")
        self._actual_handles: dict[int, object] = {}
        self._ghost_handles: dict[int, object] = {}
        self._force_handle = None
        self._sliders: list[object] = []
        self._status_md = None
        self._enable_cb = None

    def _build_scene(self) -> None:
        self.server.scene.add_grid(
            "/grid",
            width=0.5,
            height=0.5,
            cell_size=0.05,
            cell_thickness=1.0,
            section_size=0.25,
        )
        self.server.scene.add_frame("/origin", axes_length=0.04, axes_radius=0.002)

        for gid, name, verts, faces, color in self._geoms:
            self._actual_handles[gid] = self.server.scene.add_mesh_simple(
                f"/hand/actual/{name}",
                vertices=verts,
                faces=faces,
                color=color,
            )
            if self.control_enabled:
                self._ghost_handles[gid] = self.server.scene.add_mesh_simple(
                    f"/hand/target/{name}",
                    vertices=verts,
                    faces=faces,
                    color=_GHOST_COLOR,
                    opacity=0.32,
                    visible=False,
                )

    def _build_gui(self) -> None:
        mode_tag = "Interactive control" if self.control_enabled else "Read-only monitor"
        dev_desc = self.controller.device_description or self.controller.transport.name
        self.server.gui.add_markdown(f"**aiotesollo** | {mode_tag}\n\n`{dev_desc}`")
        self._status_md = self.server.gui.add_markdown("Waiting for telemetry...")

        mount_dd = self.server.gui.add_dropdown(
            "Mount orientation",
            options=("up", "down"),
            initial_value=self.mount,
        )

        @mount_dd.on_update
        def _on_mount(_event) -> None:
            self.mount = str(mount_dd.value)

        tare_btn = self.server.gui.add_button("Zero F/T (software tare)")

        @tare_btn.on_click
        def _on_tare(_event) -> None:
            st = self.controller.state
            if st is not None and st["ft"] is not None:
                self._ft_tare = st["ft"].copy()

        if not self.control_enabled:
            return

        with self.server.gui.add_folder("Control (safe start: 0% duty)"):
            self._enable_cb = self.server.gui.add_checkbox("Enable impedance PD", initial_value=False)
            estop_btn = self.server.gui.add_button("ZERO DUTY (E-STOP)")
            sync_btn = self.server.gui.add_button("Sync sliders to actual")

            kp_slider = self.server.gui.add_slider(
                "kp (%/rad)", min=0.0, max=250.0, step=5.0, initial_value=float(np.mean(self.controller.kp))
            )
            kd_slider = self.server.gui.add_slider(
                "kd (%*s/rad)", min=0.0, max=20.0, step=0.5, initial_value=float(np.mean(self.controller.kd))
            )
            duty_slider = self.server.gui.add_slider(
                "max_duty (%)", min=0.0, max=25.0, step=1.0, initial_value=float(self.controller.max_duty)
            )

            @self._enable_cb.on_update
            def _on_enable(_event) -> None:
                want = bool(self._enable_cb.value)
                if want:
                    self._sync_sliders_to_actual()
                    self.controller.switch("impedance")
                    self.controller.set_now("q_desired", self._target_q)
                    self._armed = True
                else:
                    self._disarm()

            @estop_btn.on_click
            def _on_estop(_event) -> None:
                self._disarm()

            @sync_btn.on_click
            def _on_sync(_event) -> None:
                self._sync_sliders_to_actual()

            @kp_slider.on_update
            def _on_kp(_event) -> None:
                self.controller.set_gains(kp=float(kp_slider.value))

            @kd_slider.on_update
            def _on_kd(_event) -> None:
                self.controller.set_gains(kd=float(kd_slider.value))

            @duty_slider.on_update
            def _on_duty(_event) -> None:
                self.controller.max_duty = float(duty_slider.value)

        margin_deg = math.degrees(self.controller.limit_margin_rad) + 1.0
        q_init_deg = np.rad2deg(self._target_q)
        for f_idx, finger in enumerate(FINGERS):
            with self.server.gui.add_folder(f"{finger} joints (deg)", expand_by_default=(f_idx == 1)):
                for slot in range(4):
                    j = f_idx * 4 + slot
                    lo = float(JOINT_LIMITS_DEG[j, 0] + margin_deg)
                    hi = float(JOINT_LIMITS_DEG[j, 1] - margin_deg)
                    init_val = float(np.clip(q_init_deg[j], lo, hi))
                    sl = self.server.gui.add_slider(
                        JOINT_NAMES[j], min=lo, max=hi, step=0.5, initial_value=init_val
                    )
                    self._sliders.append(sl)

                    def _make_cb(joint_idx: int, slider):
                        def _cb(_event) -> None:
                            if self._syncing_sliders:
                                return
                            self._target_q[joint_idx] = math.radians(float(slider.value))
                            if self._armed and self.controller.error is None:
                                self.controller.set_now("q_desired", self._target_q)

                        return _cb

                    sl.on_update(_make_cb(j, sl))

    def _disarm(self) -> None:
        self._armed = False
        if self._enable_cb is not None and self._enable_cb.value:
            self._enable_cb.value = False
        if self.controller.state is not None and self.controller.error is None:
            self.controller.switch("duty")
            self.controller.set_now("duty", np.zeros(DOF, dtype=float))

    def _sync_sliders_to_actual(self) -> None:
        st = self.controller.state
        if st is None:
            return
        self._target_q = st["qpos"].copy()
        q_deg = np.rad2deg(self._target_q)
        self._syncing_sliders = True
        try:
            for j, sl in enumerate(self._sliders):
                sl.value = float(np.clip(q_deg[j], sl.min, sl.max))
        finally:
            self._syncing_sliders = False
        if self._armed and self.controller.error is None:
            self.controller.set_now("q_desired", self._target_q)

    def _update_meshes(self, model: HandModel, handles: dict[int, object], q: np.ndarray, *, visible: bool = True) -> None:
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

    def _update_force_vectors(self, st: dict) -> None:
        ft = st["ft"]
        if ft is None:
            return
        df = ft[:, :3] if self._ft_tare is None else (ft[:, :3] - self._ft_tare[:, :3])
        rot_m, trans_m = _mount_transform(self.mount)
        pts = np.zeros((3, 2, 3), dtype=np.float32)
        scale_m_per_N = 0.025
        for f in range(3):
            sid = int(self.actual_model._tip_ids[f])
            p_tip = rot_m @ self.actual_model.data.site_xpos[sid] + trans_m
            r_tip = rot_m @ self.actual_model.data.site_xmat[sid].reshape(3, 3)
            f_vec = r_tip @ df[f]
            pts[f, 0] = p_tip
            pts[f, 1] = p_tip + np.clip(f_vec * scale_m_per_N, -0.10, 0.10)
        self._force_handle = self.server.scene.add_line_segments(
            "/hand/ft_vectors",
            points=pts,
            colors=_FORCE_COLOR,
            thickness=4.0,
            thickness_units="screen",
        )

    def _update_status_text(self, st: dict) -> None:
        if self._status_md is None:
            return
        q_deg = np.rad2deg(st["qpos"])
        max_t = float(np.max(st["temp_C"]))
        max_i = float(np.max(np.abs(st["current_mA"])))
        max_u = float(np.max(np.abs(st["duty"])))
        if st["ft"] is not None:
            df = st["ft"][:, :3] if self._ft_tare is None else (st["ft"][:, :3] - self._ft_tare[:, :3])
            norms = np.linalg.norm(df, axis=1)
            ft_line = f"`|dF|`: F1 `{norms[0]:.2f}` / F2 `{norms[1]:.2f}` / F3 `{norms[2]:.2f}` N"
        else:
            ft_line = "`F/T`: unavailable"
        err_line = f"\n\n**STOPPED:** `{self.controller.error}`" if self.controller.error else ""
        self._status_md.content = (
            f"Ticks `{self.controller.stats['ticks']}` | Overruns `{self.controller.stats['overruns']}` | "
            f"Max duty `{max_u:.1f}%`\n\n"
            f"Temp `{max_t:.1f} C` | Current `{max_i:.0f} mA`\n\n"
            f"{ft_line}\n\n"
            f"F1 `{np.round(q_deg[:4], 1).tolist()}`  \n"
            f"F2 `{np.round(q_deg[4:8], 1).tolist()}`  \n"
            f"F3 `{np.round(q_deg[8:], 1).tolist()}`"
            f"{err_line}"
        )

    def step_once(self) -> None:
        """Push one frame of controller state into the 3D scene and sidebar."""
        st = self.controller.state
        if st is None:
            return
        self._update_meshes(self.actual_model, self._actual_handles, st["qpos"], visible=True)
        if self.control_enabled:
            self._update_meshes(self.target_model, self._ghost_handles, self._target_q, visible=self._armed)
        self._update_force_vectors(st)
        self._update_status_text(st)

    async def run(self, *, duration_s: float | None = None) -> None:
        """Start the controller and stream telemetry into the browser until interrupted."""
        await self.controller.start()
        try:
            st = self.controller.state
            assert st is not None
            self._target_q = st["qpos"].copy()
            self._ft_tare = None if st["ft"] is None else st["ft"].copy()
            if self.control_enabled:
                # Start disarmed at 0% duty until the user checks Enable in the browser.
                self.controller.switch("duty")
                self.controller.set_now("duty", np.zeros(DOF, dtype=float))

            self._build_scene()
            self._build_gui()
            self.step_once()

            period = 1.0 / self.viewer_hz
            t0 = time.monotonic()
            while not self._stop_requested:
                self.step_once()
                if duration_s is not None and (time.monotonic() - t0) >= duration_s:
                    break
                await asyncio.sleep(period)
        finally:
            try:
                self.server.stop()
            finally:
                await self.controller.stop()


def run_viewer(
    target: str | None = None,
    *,
    port_tcp: int | None = None,
    interface: str | None = "auto",
    http_port: int = 8080,
    host: str = "127.0.0.1",
    control: bool = False,
    mount: str = "up",
    max_duty: float = 18.0,
    max_force_N: float | None = 2.0,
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
    viewer = TesolloViewer(
        controller,
        host=host,
        port=http_port,
        control=control,
        mount=mount,
    )
    actual_port = viewer.server.get_port()
    print(f"Open http://{host}:{actual_port} in your browser (Ctrl+C to stop).", flush=True)
    try:
        asyncio.run(viewer.run(duration_s=duration_s))
    except KeyboardInterrupt:
        print()
    return 0
