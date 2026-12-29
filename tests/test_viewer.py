from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("viser")

from aiotesollo import TesolloController
from aiotesollo.model import MODEL_DIR
from aiotesollo.viewer import PRESET_POSES, TesolloReplayViewer, TesolloViewer, _mount_transform


def test_viewer_smoke_readonly_and_control():
    async def _run(control: bool):
        ctrl = TesolloController("mujoco", rate_hz=200.0, realtime_priority=False)
        viewer = TesolloViewer(ctrl, host="127.0.0.1", port=0, control=control, mount="down", viewer_hz=25.0)
        await viewer.run(duration_s=0.15)
        assert ctrl.stats["ticks"] > 0

    asyncio.run(_run(control=False))
    asyncio.run(_run(control=True))


def test_viewer_features_ik_gains_modes_fixture_record_and_replay(tmp_path: Path):
    fixture_path = MODEL_DIR / "meshes" / "l_dg_base_c.STL"
    assert fixture_path.exists()
    rec_path = tmp_path / "rollout.npz"

    async def _run():
        ctrl = TesolloController("mujoco", rate_hz=200.0, realtime_priority=False, max_duty=18.0)
        viewer = TesolloViewer(
            ctrl,
            host="127.0.0.1",
            port=0,
            control=True,
            mount="down",
            viewer_hz=25.0,
            fixture_stl=fixture_path,
            record_dir=tmp_path,
        )
        viewer._loop = asyncio.get_running_loop()
        await ctrl.start()
        try:
            viewer._target_q = ctrl.state["qpos"].copy()
            viewer._start_mono = 0.0
            viewer._build_scene()
            viewer._build_gui()
            assert viewer._fixture_handle is not None

            # Per-finger gains
            viewer.set_finger_gains(0, kp=190.0, kd=7.5, friction=3.0)
            assert np.allclose(ctrl.kp[:4], 190.0)
            assert np.allclose(ctrl.kd[:4], 7.5)
            assert np.allclose(ctrl.friction[:4], 3.0)

            # Arm, run IK drag, switch to duty mode, record, and save
            viewer._arm()
            assert viewer._armed
            tip_model = viewer.target_model.tip_positions(viewer._target_q)[1]
            rot, trans = _mount_transform(viewer.mount)
            target_disp = rot @ (tip_model + np.array([0.0, 0.0, 0.01])) + trans
            q_before = viewer._target_q.copy()
            q_after = viewer.apply_ik_target(1, target_disp)
            assert not np.allclose(q_after[4:8], q_before[4:8])

            viewer.start_recording(seconds=5.0)
            viewer._start_preset_move("Open", PRESET_POSES["Open"])
            await asyncio.sleep(0.12)
            viewer.step_once()

            viewer.set_control_mode("duty")
            assert ctrl.mode == "duty"
            viewer.step_once()
            saved = viewer.stop_and_save_recording(rec_path)
            assert saved == rec_path and rec_path.exists()
        finally:
            viewer._stop_requested = True
            if viewer._move_task is not None and not viewer._move_task.done():
                viewer._move_task.cancel()
                try:
                    await viewer._move_task
                except asyncio.CancelledError:
                    pass
            viewer.server.stop()
            await ctrl.stop()

        replay = TesolloReplayViewer(rec_path, host="127.0.0.1", port=0, fixture_stl=fixture_path, viewer_hz=25.0)
        await replay.run(duration_s=0.12)
        assert len(replay.q) > 0
        assert replay.mount == "down"

    asyncio.run(_run())
