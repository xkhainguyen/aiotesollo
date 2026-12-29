# aiotesollo

<div align="center">
  <img width="340" src="assets/image.png" alt="aiotesollo logo">
</div>
<p align="center">
  <a href="https://opensource.org/licenses/MIT">
    <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT">
  </a>
</p>

**aiotesollo** is an asyncio-based Python library for joint control of the **Tesollo DG-3F-M** hand over Developer Mode TCP on Linux and macOS. It runs a background host-side PD / duty loop (200 Hz default, up to 500 Hz), uses `Ruckig` for smooth joint-space moves, exposes 6-axis fingertip F/T telemetry, and includes a MuJoCo backend (`TesolloController("mujoco")`) for offline development.

The API matches [aiowuji](https://github.com/younghyopark/aiowuji), [aioflexiv](https://github.com/younghyopark/aioflexiv), and [aiofranka](https://github.com/younghyopark/aiofranka) so arm and hand controllers compose in a single asyncio script without ROS.

Hardware note: Tesollo Developer Mode holds the last received PWM duty if the host process is killed (`SIGKILL`) without sending 0% duty. Keep the hand clear and the power switch within reach.

## Installation

```bash
git clone https://github.com/xkhainguyen/aiotesollo.git
cd aiotesollo
pip install -e .            # core: numpy, ruckig (zero vendor binary SDK needed)
pip install -e ".[sim]"     # adds mujoco>=4.0 for TesolloController("mujoco"), HandModel, TesolloSim
pip install -e ".[viewer]"  # adds viser for `aiotesollo view` live 3D browser viewer
pip install -e ".[dev]"     # adds pytest + mujoco>=4.0 + viser
```

## Hardware Setup

1. Flip the Tesollo palm switch to **Developer** mode and power at 24.0 V.
2. Connect Ethernet to the hand (default IP `169.254.186.72`, port `502`). On Ubuntu, set the Ethernet interface IPv4 method to **Link-Local Only** (or static `169.254.186.10/16`). `aiotesollo` auto-detects the `169.254.x.x` interface on Linux (`SO_BINDTODEVICE`) and `en8` on macOS (`IP_BOUND_IF`), or accepts `--interface <name>` / `AIOTESOLLO_INTERFACE`.

## Quick Start

```python
import asyncio
import numpy as np
from aiotesollo import TesolloController

async def main():
    controller = TesolloController("169.254.186.72")  # or "mujoco" for simulation

    await controller.start()
    try:
        controller.switch("impedance")
        controller.kp = np.ones(controller.dof) * 150.0  # %/rad
        controller.kd = np.ones(controller.dof) * 6.0    # %*s/rad
        controller.set_freq(50)

        q0 = controller.initial_qpos.copy()
        for cnt in range(200):
            target = q0.copy()
            target[6] += 0.15 * np.sin(cnt / 50.0)
            await controller.set("q_desired", target)
    finally:
        await controller.stop()

if __name__ == "__main__":
    asyncio.run(main())
```

### Composing with `aioflexiv`

Both controllers share the same `start()` / `stop()` / `set_now()` / `"mujoco"` conventions and do not claim global signal handlers, so arm and hand run together in one event loop:

```python
arm = FlexivController("mujoco")       # or "<FLEXIV_SN>"
hand = TesolloController("mujoco")     # or "169.254.186.72"
await asyncio.gather(arm.start(), hand.start())
try:
    arm.switch("impedance")
    hand.switch("impedance")
    # Drive both from one loop using set_now() or await asyncio.gather(arm.move(...), hand.move(...))
finally:
    await asyncio.gather(arm.stop(), hand.stop())
```

## CLI Reference

```text
aiotesollo status [IP] [--port 502] [--interface auto] [--watch SECONDS]
aiotesollo view [IP|mujoco] [--http-port 8080] [--mount down|up] [--control] [--fixture-stl PATH] [--record-dir logs]
aiotesollo view --replay logs/tesollo_YYYYMMDD_HHMMSS.npz [--fixture-stl PATH]
aiotesollo zero-ft [IP] [--port 502] [--interface auto]
aiotesollo zero-duty [IP] [--port 502] [--interface auto]
```

`aiotesollo view` opens a live 3D browser dashboard (`http://127.0.0.1:8080`, requires `pip install "aiotesollo[viewer]"`) with three tabs: Control/Monitor (read-only by default; pass `--control` for disarmed-at-0% impedance or direct PWM duty sliders, Ruckig preset/bookmark moves, per-finger `kp`/`kd`/`friction` gains, 3D fingertip IK drag handles, and an immediate Zero-Duty E-Stop button), Plots (rolling `|dF|` force, joint tracking, duty, and current charts), and Record & Scene (one-click `.npz` recording, software and hardware F/T zeroing, 3D force arrows and labels, joint-limit and self-collision color highlights, and optional `--fixture-stl` mesh overlay). Recorded `.npz` files can be inspected offline with `aiotesollo view --replay <file.npz>`.

After a successful hardware connection, `aiotesollo` saves the IP, port, and interface in `~/.config/aiotesollo/config.json` (override with `AIOTESOLLO_CONFIG`).

## Units & Modes

- **Angles / velocities:** `qpos` in rad, `qvel` in rad/s (causal 30 ms windowed finite difference, avoiding the coarse `int8` wire velocity).
- **Control effort:** PWM duty in `%` (`-100..100`, quantized to `0.1%` steps on the wire, bounded by `max_duty`, default `20.0%`, hard cap `30.0%`).
- **`impedance` mode:** `duty = clip(kp * (q_desired - q) + kd * (qd_desired - qd) + friction * tanh(qd_desired / friction_velocity) + duty_ff, -max_duty, max_duty)` with `kp` in `%/rad` and `kd` in `%*s/rad`.
- **`duty` mode:** sends `duty` (`%`) directly to all 12 motors.
- **State (`controller.state`):** `qpos`, `qvel`, `duty`, `current_mA`, `temp_C`, `ft` (`(3, 6)` N and N*m, or `None`), `error`, `host_ns`.

## Safety Guards

Every loop tick checks firmware error register, finite telemetry, motor temperature (`max_temp`, 55 C), supply current (`max_current_mA`, 250 mA), estimated motor current (`current_mA / (max_recent_duty / 100) <= max_motor_current_mA`, 600 mA), hardware joint-limit margin on driven joints (`limit_margin_deg`, 5 deg), and optional `max_force_N` and `max_tracking_error` (rad). Any fault sends `0%` duty 3 times and latches `controller.error`. Pass `dry_run=True` to run the telemetry loop read-only without sending any motor commands.

## License

MIT (see [LICENSE](LICENSE)). Bundled Tesollo DG-3F-M meshes are BSD 3-Clause (see [src/aiotesollo/models/dg3f_m/LICENSE](src/aiotesollo/models/dg3f_m/LICENSE)).

## Acknowledgments

- API design, asyncio control architecture, and logo style inspired by [Younghyo Park](https://github.com/younghyopark) and the `aio*` robotics libraries ([aiofranka](https://github.com/younghyopark/aiofranka), [aioflexiv](https://github.com/younghyopark/aioflexiv), [aiowuji](https://github.com/younghyopark/aiowuji))
- Hardware testing and DG-3F-M Developer Mode safety notes with [Vatsal Patel](https://github.com/patelvatsalv)
- Official Developer Mode TCP protocol ([dg_tcp_comm](https://github.com/tesollodelto/dg_tcp_comm)) and DG-3F-M meshes ([dg3f_m_ros2](https://github.com/tesollodelto/dg3f_m_ros2)) from [Tesollo](https://github.com/tesollodelto) (BSD 3-Clause)
- Trajectory generation with [Ruckig](https://github.com/pantor/ruckig)
