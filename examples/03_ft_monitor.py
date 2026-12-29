#!/usr/bin/env python3
"""Read-only 6-axis fingertip F/T stream (dry_run=True sends zero commands)."""
from __future__ import annotations

import argparse
import asyncio

import numpy as np

from aiotesollo import TesolloController


async def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only fingertip F/T monitor.")
    parser.add_argument("target", nargs="?", help="Hand IP (default: saved or 169.254.186.72), or 'mujoco'")
    parser.add_argument("--interface", default="auto")
    args = parser.parse_args()

    controller = TesolloController(args.target, interface=args.interface, dry_run=True, rate_hz=100.0)
    await controller.start()
    try:
        base_ft = None if controller.state["ft"] is None else controller.state["ft"].copy()
        if base_ft is None:
            print("Connected hand reports no fingertip F/T sensor.")
            return 1
        print("Streaming delta F/T at 10 Hz (read-only). Ctrl+C to stop.")
        while True:
            await controller.wait(0.1)
            df = controller.state["ft"][:, :3] - base_ft[:, :3]
            norms = np.linalg.norm(df, axis=1)
            print(f"|dF| N: F1={norms[0]:5.2f}  F2={norms[1]:5.2f}  F3={norms[2]:5.2f}")
    except KeyboardInterrupt:
        print()
    finally:
        await controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
