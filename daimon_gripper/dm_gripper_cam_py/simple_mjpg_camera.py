#!/usr/bin/env python3
from __future__ import annotations

import argparse
import socket
import threading
import time
from typing import Optional

import cv2
import grpc
import numpy as np

import camera_proxy_pb2
import camera_proxy_pb2_grpc
from udp_frame import FrameReassembler, UdpFrameError


def pick_client_ip(host: str, port: int) -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((host, port))
        return sock.getsockname()[0]
    finally:
        sock.close()


def list_capabilities(stub, device: str, timeout: float) -> None:
    resp = stub.ListCapabilities(
        camera_proxy_pb2.CapabilityRequest(device=device),
        timeout=timeout,
    )
    if not resp.cameras:
        print("未查询到相机能力")
        return

    for camera in resp.cameras:
        print(f"设备: {camera.device or '(default)'}")
        for codec in camera.codecs:
            print(f"  编码: {codec.codec}")
            for mode in codec.modes:
                fps = ",".join(str(v) for v in mode.fps)
                print(f"    {mode.width}x{mode.height} @ [{fps}] fps")


class StreamEvents:
    def __init__(self):
        self.session_id: Optional[str] = None
        self.codec: Optional[str] = None
        self.width: Optional[int] = None
        self.height: Optional[int] = None
        self.fps: Optional[int] = None
        self.server_frames_sent = 0
        self.error: Optional[str] = None
        self.started = threading.Event()
        self.stopped = threading.Event()


def consume_events(events_iter, state: StreamEvents) -> None:
    try:
        for event in events_iter:
            event_name = camera_proxy_pb2.StreamEvent.Type.Name(event.type)
            if event.type == camera_proxy_pb2.StreamEvent.STARTED:
                state.session_id = event.session_id
                state.codec = event.codec
                state.width = event.width
                state.height = event.height
                state.fps = event.fps
                print(
                    f"[camera] STARTED session={event.session_id} "
                    f"{event.codec} {event.width}x{event.height}@{event.fps} "
                    f"device={event.device}",
                    flush=True,
                )
                state.started.set()
            elif event.type == camera_proxy_pb2.StreamEvent.STATS:
                state.server_frames_sent = event.frames_sent
            elif event.type == camera_proxy_pb2.StreamEvent.ERROR:
                state.error = event.message or "stream error"
                print(f"[camera] ERROR: {state.error}", flush=True)
                state.stopped.set()
                break
            elif event.type == camera_proxy_pb2.StreamEvent.STOPPED:
                print(f"[camera] STOPPED: {event.message}", flush=True)
                state.stopped.set()
                break
            else:
                print(f"[camera] {event_name}: {event.message}", flush=True)
    except grpc.RpcError as exc:
        if exc.code() != grpc.StatusCode.CANCELLED:
            state.error = f"gRPC event stream failed: {exc}"
            print(f"[camera] {state.error}", flush=True)
    finally:
        state.stopped.set()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal MJPG camera viewer without remote_camera.py")
    parser.add_argument("--host", default="192.168.127.10")
    parser.add_argument("--port", type=int, default=50088)
    parser.add_argument("--codec", default="MJPG", choices=("MJPG",), help="Only MJPG is supported here")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--device", default="")
    parser.add_argument("--client-ip", default="")
    parser.add_argument("--bind-host", default="0.0.0.0")
    parser.add_argument("--udp-port", type=int, default=0)
    parser.add_argument("--max-datagram", type=int, default=1200)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--window-name", default="DM Fish Camera MJPG")
    parser.add_argument("--list", action="store_true", help="List camera capabilities and exit")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    target = f"{args.host}:{args.port}"

    channel = grpc.insecure_channel(target)
    grpc.channel_ready_future(channel).result(timeout=args.timeout)
    stub = camera_proxy_pb2_grpc.CameraProxyStub(channel)

    if args.list:
        list_capabilities(stub, args.device, args.timeout)
        channel.close()
        return 0

    client_ip = args.client_ip or pick_client_ip(args.host, args.port)
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind((args.bind_host, args.udp_port))
    udp_sock.settimeout(1.0)
    local_udp_port = udp_sock.getsockname()[1]

    request = camera_proxy_pb2.StreamRequest(
        codec=args.codec,
        width=args.width,
        height=args.height,
        fps=args.fps,
        udp_port=local_udp_port,
        client_ip=client_ip,
        device=args.device,
        max_datagram=args.max_datagram,
    )

    print(
        f"[camera] opening {target}, client_ip={client_ip}, udp={args.bind_host}:{local_udp_port}",
        flush=True,
    )
    events_iter = stub.OpenStream(request, timeout=None)
    state = StreamEvents()
    event_thread = threading.Thread(target=consume_events, args=(events_iter, state), daemon=True)
    event_thread.start()

    if not state.started.wait(timeout=args.timeout):
        events_iter.cancel()
        udp_sock.close()
        channel.close()
        print(f"相机流启动超时: {state.error or 'no STARTED event'}")
        return 1

    reassembler = FrameReassembler(timeout_sec=0.5)
    decoded = 0
    last_stats = time.monotonic()
    last_decoded = 0

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    try:
        while not state.stopped.is_set():
            try:
                datagram, _addr = udp_sock.recvfrom(max(65535, args.max_datagram + 512))
            except socket.timeout:
                cv2.waitKey(1)
                continue

            try:
                completed = reassembler.push(datagram)
            except UdpFrameError as exc:
                print(f"[camera] UDP frame ignored: {exc}", flush=True)
                continue
            if completed is None:
                continue
            if completed.codec != "MJPG":
                print(f"[camera] unsupported UDP codec: {completed.codec}", flush=True)
                continue

            frame = cv2.imdecode(np.frombuffer(completed.payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                print("[camera] JPEG decode failed", flush=True)
                continue

            decoded += 1
            cv2.imshow(args.window_name, frame)

            now = time.monotonic()
            if now - last_stats >= 1.0:
                fps = (decoded - last_decoded) / (now - last_stats)
                print(
                    f"[camera] decode_fps={fps:.1f} frame_id={completed.frame_id} "
                    f"decoded={decoded} server_sent={state.server_frames_sent}",
                    flush=True,
                )
                last_stats = now
                last_decoded = decoded

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if state.session_id:
            try:
                stub.StopStream(
                    camera_proxy_pb2.StopStreamRequest(session_id=state.session_id),
                    timeout=2,
                )
            except grpc.RpcError as exc:
                print(f"[camera] StopStream failed: {exc}", flush=True)
        try:
            events_iter.cancel()
        except Exception:
            pass
        udp_sock.close()
        channel.close()
        cv2.destroyAllWindows()
        print("[camera] closed", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
