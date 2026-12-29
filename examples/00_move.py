#!/usr/bin/env python3
"""Move one joint per finger out and back using Ruckig trajectories."""
from __future__ import annotations

import argparse
import asyncio

from aiotesollo import FINGERS, JOINT_LIMITS, JOINT_NAMES, TesolloController


async def main() -> int:
    parser = argparse.ArgumentParser(description="Move one joint of each finger out and back.")
    parser.add_argument("target", nargs="?", help="Hand IP (default: saved or 169.254.186.72), or 'mujoco'")
    parser.add_argument("--interface", default="auto", help="Ethernet interface ('auto', 'none', 'enx...', 'en8')")
    parser.add_argument("--slot", type=int, default=3, choices=range(1, 5), help="Joint per finger, 1..4 (default: 3)")
    parser.add_argument("--delta", type=float, default=0.25, help="Stroke amplitude in rad (default: 0.25)")
    parser.add_argument("--max-velocity", type=float, default=0.8, help="rad/s (default: 0.8)")
    parser.add_argument("--max-acceleration", type=float, default=3.0, help="rad/s^2 (default: 3.0)")
    parser.add_argument("--max-jerk", type=float, default=20.0, help="rad/s^3 (default: 20.0)")
    parser.add_argument("--cycles", type=int, default=2, help="Out-and-back strokes per finger (default: 2)")
    args = parser.parse_args()

    speed = dict(
        max_velocity=args.max_velocity,
        max_acceleration=args.max_acceleration,
        max_jerk=args.max_jerk,
    )
    joints = [finger * 4 + args.slot - 1 for finger in range(len(FINGERS))]

    controller = TesolloController(args.target, interface=args.interface, max_duty=15.0)
    await controller.start()
    try:
        q0 = controller.initial_qpos.copy()
        for joint in joints:
            low, high = JOINT_LIMITS[joint]
            if not (low + controller.limit_margin_rad <= q0[joint] + args.delta <= high - controller.limit_margin_rad):
                raise ValueError(f"{JOINT_NAMES[joint]} target would breach hardware limit margin")

        for joint in joints:
            print(f"{JOINT_NAMES[joint]}: {args.delta:+.2f} rad and back, {args.cycles}x")
            target = q0.copy()
            target[joint] += args.delta
            for _ in range(args.cycles):
                await controller.move(target, **speed)
                await controller.move(q0, **speed)
    finally:
        await controller.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
