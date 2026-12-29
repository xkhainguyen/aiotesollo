#!/usr/bin/env python3
"""Hold the initial pose softly with host-side joint impedance."""
from __future__ import annotations

import argparse
import asyncio

import numpy as np

from aiotesollo import TesolloController


async def main() -> int:
    parser = argparse.ArgumentParser(description="Hold the initial pose with soft host PD.")
    parser.add_argument("target", nargs="?", help="Hand IP (default: saved or 169.254.186.72), or 'mujoco'")
    parser.add_argument("--interface", default="auto")
    parser.add_argument("--kp", type=float, default=35.0, help="Proportional gain in %%/rad (default: 35.0)")
    parser.add_argument("--kd", type=float, default=2.0, help="Derivative gain in %%*s/rad (default: 2.0)")
    parser.add_argument("--max-duty", type=float, default=12.0, help="Duty cap in %% (default: 12.0)")
    args = parser.parse_args()

    controller = TesolloController(args.target, interface=args.interface, max_duty=args.max_duty)
    await controller.start()
    try:
        controller.switch("impedance")
        controller.kp = np.ones(controller.dof) * args.kp
        controller.kd = np.ones(controller.dof) * args.kd
        controller.set_freq(50)

        q0 = controller.initial_qpos.copy()
        print("Holding initial pose. Ctrl+C to stop.")
        while True:
            await controller.set("q_desired", q0)
    except KeyboardInterrupt:
        print()
    finally:
        await controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
