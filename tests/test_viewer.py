from __future__ import annotations

import asyncio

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
