"""aiotesollo command line: read-only status, F/T zeroing, and emergency duty release."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import time

import numpy as np

from .config import get_last_connection, save_last_connection
from .hand import DEFAULT_IP, DEFAULT_PORT, JOINT_LIMITS_DEG, JOINT_NAMES
from .transport import TcpTransport, describe


def _get_version() -> str:
    try:
        return version("aiotesollo")
    except PackageNotFoundError:
        return "0+unknown"


def _resolve_args(ip: str | None, port: int | None, interface: str | None) -> tuple[str, int, str | None]:
    saved = get_last_connection()
    out_ip = ip if ip else saved.get("ip", DEFAULT_IP)
    out_port = port if port is not None else saved.get("port", DEFAULT_PORT)
    out_iface = interface if interface is not None else saved.get("interface", "auto")
    return out_ip, out_port, out_iface


def cmd_status(args: argparse.Namespace) -> int:
    ip, port, iface = _resolve_args(args.ip, args.port, args.interface)
    transport = TcpTransport(ip=ip, port=port, interface=iface, read_only=True, read_sensor=True)
    info, layout = transport.connect()
    try:
        save_last_connection(ip, port=port, interface=transport.bound_interface or iface)
        sample = transport.read()
        print(f"Device:    {describe(info, layout)}")
        print(f"Address:   {ip}:{port} (interface: {transport.bound_interface or 'OS route'})")
        print(f"Error reg: {sample.error if sample.error is not None else '-'}\n")
        print(f"{'joint':<7}{'pos(deg)':>10}{'pos(rad)':>10}{'range(deg)':>14}{'cur(mA)':>9}{'temp(C)':>9}")
        for i in range(layout.motors):
            label = JOINT_NAMES[i] if i < len(JOINT_NAMES) else layout.joint_label(i)
            q_rad = sample.qpos[i]
            q_deg = np.rad2deg(q_rad)
            rng = f"[{JOINT_LIMITS_DEG[i, 0]:.0f},{JOINT_LIMITS_DEG[i, 1]:.0f}]" if i < len(JOINT_LIMITS_DEG) else "-"
            print(f"{label:<7}{q_deg:10.2f}{q_rad:10.4f}{rng:>14}{sample.current_mA[i]:9.0f}{sample.temp_C[i]:9.1f}")
        if sample.ft is not None:
            print("\nFingertip F/T (N, Nm):")
            for f in range(layout.fingers):
                w = sample.ft[f]
                print(f"  F{f + 1}: F=[{w[0]:+6.2f}, {w[1]:+6.2f}, {w[2]:+6.2f}] N  "
                      f"T=[{w[3]:+6.3f}, {w[4]:+6.3f}, {w[5]:+6.3f}] Nm")

        if args.watch > 0.0:
            print(f"\nStreaming telemetry for {args.watch:.1f} s (Ctrl+C to stop)...", flush=True)
            base_ft = None if sample.ft is None else sample.ft.copy()
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < args.watch:
                s = transport.read()
                dt = time.perf_counter() - t0
                if s.ft is not None and base_ft is not None:
                    df = np.linalg.norm(s.ft[:, :3] - base_ft[:, :3], axis=1)
                    ft_str = "  ".join(f"F{f + 1}={df[f]:.2f}N" for f in range(len(df)))
                else:
                    ft_str = "no F/T"
                q_deg = np.rad2deg(s.qpos)
                print(f"  t={dt:5.1f}s | J3=[{q_deg[2]:5.1f}, {q_deg[6]:5.1f}, {q_deg[10]:5.1f}] deg | dF: {ft_str}", flush=True)
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        transport.close()
    return 0


def cmd_zero_ft(args: argparse.Namespace) -> int:
    ip, port, iface = _resolve_args(args.ip, args.port, args.interface)
    transport = TcpTransport(ip=ip, port=port, interface=iface, read_only=False, read_sensor=True)
    transport.connect()
    try:
        transport.zero_ft()
        print(f"Sent F/T zero-offset command to {ip}:{port}")
    finally:
        transport.close()
    return 0


def cmd_zero_duty(args: argparse.Namespace) -> int:
    ip, port, iface = _resolve_args(args.ip, args.port, args.interface)
    transport = TcpTransport(ip=ip, port=port, interface=iface, read_only=False, read_sensor=False)
    _, layout = transport.connect()
    try:
        zeros = np.zeros(layout.motors, dtype=float)
        for _ in range(3):
            transport.send_duty(zeros)
        print(f"Sent 0% duty (3x) to all {layout.motors} motors on {ip}:{port}")
    finally:
        transport.close()
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    from .viewer import run_viewer

    return run_viewer(
        args.ip,
        port_tcp=args.port,
        interface=args.interface or "auto",
        http_port=args.http_port,
        host=args.host,
        control=args.control,
        mount=args.mount,
        max_duty=args.max_duty,
        max_force_N=None if args.max_force <= 0 else args.max_force,
        fixture_stl=args.fixture_stl,
        record_dir=args.record_dir,
        replay=args.replay,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aiotesollo", description="Tesollo DG-3F-M Developer Mode tools")
    parser.add_argument("--version", action="version", version=f"aiotesollo {_get_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_conn(p: argparse.ArgumentParser) -> None:
        p.add_argument("ip", nargs="?", help=f"Hand IPv4 address (default: saved or {DEFAULT_IP})")
        p.add_argument("--port", type=int, default=None, help=f"TCP port (default: {DEFAULT_PORT})")
        p.add_argument("--interface", default=None, help="Ethernet interface ('auto', 'none', 'enx...', 'en8')")

    p_status = sub.add_parser("status", help="Show hand firmware, joints, and F/T sensors (read-only)")
    add_conn(p_status)
    p_status.add_argument("--watch", type=float, default=0.0, help="Stream live telemetry for N seconds")
    p_status.set_defaults(func=cmd_status)

    p_view = sub.add_parser("view", help="Open live 3D browser viewer (read-only unless --control)")
    p_view.add_argument("ip", nargs="?", help=f"Hand IPv4 address, 'mujoco', or omit for saved/{DEFAULT_IP}")
    p_view.add_argument("--port", type=int, default=None, help=f"TCP port (default: {DEFAULT_PORT})")
    p_view.add_argument("--interface", default=None, help="Ethernet interface ('auto', 'none', 'enx...', 'en8')")
    p_view.add_argument("--http-port", type=int, default=8080, help="Browser HTTP port (default: 8080)")
    p_view.add_argument("--host", default="127.0.0.1", help="Bind address for browser server (default: 127.0.0.1)")
    p_view.add_argument("--mount", choices=("up", "down"), default=None, help="Display orientation (default: down, or recorded value in --replay)")
    p_view.add_argument("--control", action="store_true", help="Enable interactive impedance/duty control (starts disarmed)")
    p_view.add_argument("--max-duty", type=float, default=18.0, help="Duty cap in %% when --control is set (default: 18)")
    p_view.add_argument("--max-force", type=float, default=10.0, help="F/T stop threshold in N when --control is set (default: 10, 0 disables)")
    p_view.add_argument("--fixture-stl", default=None, help="Optional STL/OBJ fixture mesh to overlay in the 3D scene")
    p_view.add_argument("--record-dir", default="logs", help="Directory for saved .npz recordings (default: logs)")
    p_view.add_argument("--replay", default=None, help="Replay a recorded .npz file offline without hardware")
    p_view.set_defaults(func=cmd_view)

    p_ft = sub.add_parser("zero-ft", help="Zero the fingertip F/T sensor offsets")
    add_conn(p_ft)
    p_ft.set_defaults(func=cmd_zero_ft)

    p_zd = sub.add_parser("zero-duty", help="Send 0%% duty to all motors immediately")
    add_conn(p_zd)
    p_zd.set_defaults(func=cmd_zero_duty)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
