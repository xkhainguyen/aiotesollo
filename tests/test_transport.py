from __future__ import annotations

import socket
import struct
import threading

import numpy as np
import pytest

from aiotesollo.hand import DEFAULT_HOME_QPOS, DOF
from aiotesollo.transport import (
    CMD_GET_DATA,
    CMD_GET_INFO,
    CMD_SET_DUTY,
    CMD_SET_FT_OFFSET,
    HEADER_BYTES,
    HandInfo,
    Layout,
    TcpTransport,
    describe,
    pack_duty_packet,
    resolve_interface,
)


def _build_info_reply(product_id=0x3F02, fw=(3, 1), sensor_code=0x01, sensor_byte=0x07) -> bytes:
    body = struct.pack(">HBBBB", product_id, fw[0], fw[1], sensor_code, sensor_byte)
    return struct.pack(">HB", HEADER_BYTES + len(body), CMD_GET_INFO) + body


def _build_data_reply(q_deg, cur_mA, temp_C, vel_raw, ft, error=0) -> bytes:
    payload = bytearray()
    for i in range(DOF):
        payload += struct.pack(
            ">Bhhhb",
            i + 1,
            int(round(q_deg[i] * 10)),
            int(round(cur_mA[i])),
            int(round(temp_C[i] * 10)),
            int(vel_raw[i]),
        )
    for f in range(3):
        fx, fy, fz, tx, ty, tz = ft[f]
        payload += struct.pack(
            ">6h",
            int(round(fx * 10)),
            int(round(fy * 10)),
            int(round(fz * 10)),
            int(round(tx * 1000)),
            int(round(ty * 1000)),
            int(round(tz * 1000)),
        )
    payload += struct.pack(">H", error)
    return struct.pack(">HB", HEADER_BYTES + len(payload), CMD_GET_DATA) + bytes(payload)


def test_layout_and_duty_packing():
    info = HandInfo(product_id=0x3F02, firmware=(3, 0), sensor_code=0x01, sensor_byte=0x07)
    layout = Layout(info, read_sensor=True)
    assert layout.name == "DG-3F-M"
    assert layout.motors == 12
    assert layout.fingers == 3
    assert layout.read_ft is True
    assert layout.read_error is True
    assert "DG-3F-M" in describe(info, layout)

    q_deg = np.rad2deg(DEFAULT_HOME_QPOS)
    cur = np.arange(DOF, dtype=float) * 5.0
    temp = np.full(DOF, 34.5)
    vel = np.zeros(DOF)
    ft = np.array([[0.5, -0.2, 1.4, 0.01, -0.02, 0.003]] * 3)
    reply = _build_data_reply(q_deg, cur, temp, vel, ft, error=0)
    sample = layout.parse(reply)
    assert np.allclose(sample.qpos, DEFAULT_HOME_QPOS, atol=1e-3)
    assert np.allclose(sample.current_mA, cur)
    assert np.allclose(sample.temp_C, temp, atol=0.1)
    assert sample.ft is not None and np.allclose(sample.ft, ft, atol=1e-3)
    assert sample.error == 0

    pkt = pack_duty_packet(np.array([10.5, -3.2] + [0.0] * 10))
    length, cmd = struct.unpack_from(">HB", pkt, 0)
    assert length == HEADER_BYTES + 3 * DOF
    assert cmd == CMD_SET_DUTY
    mid0, val0 = struct.unpack_from(">Bh", pkt, HEADER_BYTES)
    mid1, val1 = struct.unpack_from(">Bh", pkt, HEADER_BYTES + 3)
    assert (mid0, val0) == (1, 105)
    assert (mid1, val1) == (2, -32)


def test_interface_resolution(monkeypatch):
    monkeypatch.delenv("AIOTESOLLO_INTERFACE", raising=False)
    assert resolve_interface("none") is None
    assert resolve_interface("enp4s0") == "enp4s0"
    monkeypatch.setenv("AIOTESOLLO_INTERFACE", "enx123456")
    assert resolve_interface("auto") == "enx123456"


def test_tcp_transport_roundtrip_over_loopback():
    received_duties: list[list[int]] = []
    zero_ft_seen = threading.Event()
    stop = threading.Event()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    q_deg = np.rad2deg(DEFAULT_HOME_QPOS)
    ft = np.zeros((3, 6))

    def _serve():
        conn, _ = srv.accept()
        conn.settimeout(1.0)
        try:
            while not stop.is_set():
                try:
                    head = conn.recv(2)
                except socket.timeout:
                    continue
                if not head:
                    break
                length = struct.unpack(">H", head)[0]
                rest = conn.recv(length - 2)
                cmd = rest[0]
                if cmd == CMD_GET_INFO:
                    conn.sendall(_build_info_reply())
                elif cmd == CMD_GET_DATA:
                    conn.sendall(_build_data_reply(q_deg, np.zeros(DOF), np.full(DOF, 30.0), np.zeros(DOF), ft))
                elif cmd == CMD_SET_DUTY:
                    vals = [struct.unpack_from(">Bh", rest, 1 + 3 * i)[1] for i in range(DOF)]
                    received_duties.append(vals)
                elif cmd == CMD_SET_FT_OFFSET:
                    zero_ft_seen.set()
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()

    tr = TcpTransport("127.0.0.1", port=port, interface="none", timeout=0.5)
    try:
        info, layout = tr.connect()
        assert info.product_id == 0x3F02
        assert layout.motors == 12
        s = tr.read()
        assert np.allclose(s.qpos, DEFAULT_HOME_QPOS, atol=1e-3)
        tr.send_duty(np.array([5.0] + [0.0] * 11))
        tr.zero_ft()
        assert zero_ft_seen.wait(timeout=1.0)
    finally:
        tr.close()
        stop.set()
        t.join(timeout=1.0)

    assert received_duties and received_duties[0][0] == 50
