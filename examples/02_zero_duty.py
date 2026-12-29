#!/usr/bin/env python3
"""Run in duty mode with 0% PWM while printing live joint angles and temperatures."""
from __future__ import annotations

import argparse
import asyncio

import numpy as np

from aiotesollo import TesolloController


async def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-duty telemetry monitor.")
    parser.add_argument("target", nargs="?", help="Hand IP (default: saved or 169.254.186.72), or 'mujoco'")
    parser.add_argument("--interface", default="auto")
    args = parser.parse_args()

    controller = TesolloController(args.target, interface=args.interface)
    await controller.start()
    try:
        controller.switch("duty")
        controller.set_freq(10)
        zeros = np.zeros(controller.dof)
        print("Streaming 0% duty. Ctrl+C to stop.")
        while True:
            await controller.set("duty", zeros)
            q_deg = np.rad2deg(controller.state["qpos"])
            print(f"F1={q_deg[:4].round(1)}  F2={q_deg[4:8].round(1)}  F3={q_deg[8:].round(1)}")
    except KeyboardInterrupt:
        print()
    finally:
        await controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
