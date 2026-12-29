"""Persistent connection configuration for aiotesollo (~/.config/aiotesollo/config.json)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def config_path() -> Path:
    override = os.environ.get("AIOTESOLLO_CONFIG")
    if override:
        return Path(override).expanduser()

    config_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(config_home).expanduser() if config_home else Path.home() / ".config"
    return base / "aiotesollo" / "config.json"


def load_config() -> dict[str, Any]:
    path = config_path()
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid aiotesollo config at {path}: expected a JSON object")
    return data


def get_last_connection() -> dict[str, Any]:
    cfg = load_config()
    out: dict[str, Any] = {}
    ip = cfg.get("last_ip")
    if isinstance(ip, str) and ip.strip():
        out["ip"] = ip.strip()
    port = cfg.get("last_port")
    if isinstance(port, int) and 1 <= port <= 65535:
        out["port"] = port
    iface = cfg.get("last_interface")
    if isinstance(iface, str) and iface.strip():
        out["interface"] = iface.strip()
    return out


def save_last_connection(
    ip: str,
    *,
    port: int | None = None,
    interface: str | None = None,
) -> None:
    cleaned = ip.strip()
    if not cleaned:
        raise ValueError("ip must not be empty")

    path = config_path()
    cfg = load_config()
    cfg["last_ip"] = cleaned
    if port is not None:
        cfg["last_port"] = int(port)
    if interface is not None and interface.strip():
        cfg["last_interface"] = interface.strip()

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp_path.replace(path)
