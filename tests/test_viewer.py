from __future__ import annotations

import asyncio

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("viser")

from aiotesollo import TesolloController
from aiotesollo.viewer import TesolloViewer


def test_viewer_smoke_readonly_and_control():
    async def _run(control: bool):
        ctrl = TesolloController("mujoco", rate_hz=200.0, realtime_priority=False)
        viewer = TesolloViewer(ctrl, host="127.0.0.1", port=0, control=control, mount="down", viewer_hz=25.0)
        await viewer.run(duration_s=0.15)
        assert ctrl.stats["ticks"] > 0

    asyncio.run(_run(control=False))
    asyncio.run(_run(control=True))


def test_viewer_arm_disarm_and_slider_sync():
    async def _run():
        ctrl = TesolloController("mujoco", rate_hz=200.0, realtime_priority=False, max_duty=18.0, max_force_N=8.0)
        viewer = TesolloViewer(ctrl, host="127.0.0.1", port=0, control=True, mount="down", viewer_hz=25.0)
        viewer._loop = asyncio.get_running_loop()
        await ctrl.start()
        try:
            assert ctrl.max_force_N is None
            viewer._target_q = ctrl.state["qpos"].copy()
            viewer._build_scene()
            viewer._build_gui()
            viewer._arm()
            assert viewer._armed
            assert ctrl.mode == "impedance"
            assert ctrl.max_force_N == 8.0
            viewer.step_once()
            viewer._disarm()
            assert not viewer._armed
            assert ctrl.mode == "duty"
            assert np.allclose(ctrl.duty, 0.0)
            assert ctrl.max_force_N is None
        finally:
            viewer.server.stop()
            await ctrl.stop()

    asyncio.run(_run())
