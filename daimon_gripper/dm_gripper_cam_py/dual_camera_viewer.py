#!/usr/bin/env python3
from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2

from remote_camera import RemoteCameraCapture


@dataclass
class CameraSpec:
    name: str
    host: str
    udp_port: int


class CameraWorker:
    def __init__(self, spec: CameraSpec, args: argparse.Namespace):
        self.spec = spec
        self.cap = RemoteCameraCapture(
            host=spec.host,
            port=args.port,
            codec=args.codec,
            width=args.width,
            height=args.height,
            fps=args.fps,
            window_name=spec.name,
            client_ip=args.client_ip,
            udp_port=spec.udp_port,
            bind_host=args.bind_host,
            device=args.device,
        )
        self.frame = None
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.frames_this_interval = 0
        self.last_stats_time = time.monotonic()

    def open(self) -> None:
        self.cap.open()
        print(
            f"[{self.spec.name}] opened {self.cap.get('codec')} "
            f"{self.cap.get('width')}x{self.cap.get('height')}@{self.cap.get('fps')} "
            f"host={self.spec.host} device={self.cap.get('device')} "
            f"session={self.cap.get('session_id')}",
            flush=True,
        )

    def start(self, read_timeout: float) -> None:
        self.thread = threading.Thread(target=self._run, args=(read_timeout,), daemon=True)
        self.thread.start()

    def _run(self, read_timeout: float) -> None:
        while not self.stop_event.is_set() and self.cap.isOpened():
            ok, frame = self.cap.read(timeout=read_timeout)
            if not ok:
                self.error = self.cap.get("error")
                continue
            with self.frame_lock:
                self.frame = frame
            self.frames_this_interval += 1

    def latest_frame(self):
        with self.frame_lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def maybe_print_stats(self, interval: float) -> None:
        now = time.monotonic()
        elapsed = now - self.last_stats_time
        if elapsed < interval:
            return
        decode_fps = self.frames_this_interval / elapsed
        print(
            f"[{self.spec.name}] decode_fps={decode_fps:.1f} "
            f"frame_id={self.cap.get('frame_id')} "
            f"decoded={self.cap.get('decoded_frames')} "
            f"dropped={self.cap.get('dropped_frames')} "
            f"drop_ratio={self.cap.get('drop_ratio') * 100:.1f}% "
            f"server_sent={self.cap.get('server_frames_sent')}",
            flush=True,
        )
        self.frames_this_interval = 0
        self.last_stats_time = now

    def close(self) -> None:
        self.stop_event.set()
        self.cap.release()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Display left and right remote camera streams")
    parser.add_argument("--left-host", default="192.168.14.11")
    parser.add_argument("--right-host", default="192.168.10.11")
    parser.add_argument("--port", type=int, default=50088)
    parser.add_argument("--codec", choices=("HEVC", "MJPG"), default="MJPG")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--read-timeout", type=float, default=0.5)
    parser.add_argument("--stats-interval", type=float, default=1.0)
    parser.add_argument("--client-ip", default="")
    parser.add_argument("--bind-host", default="0.0.0.0")
    parser.add_argument("--left-udp-port", type=int, default=0)
    parser.add_argument("--right-udp-port", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--left-window-name", default="Left Camera")
    parser.add_argument("--right-window-name", default="Right Camera")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    workers = [
        CameraWorker(CameraSpec(args.left_window_name, args.left_host, args.left_udp_port), args),
        CameraWorker(CameraSpec(args.right_window_name, args.right_host, args.right_udp_port), args),
    ]

    try:
        for worker in workers:
            worker.open()
            cv2.namedWindow(worker.spec.name, cv2.WINDOW_NORMAL)
            worker.start(args.read_timeout)

        while True:
            any_open = False
            for worker in workers:
                if worker.cap.isOpened():
                    any_open = True
                frame = worker.latest_frame()
                if frame is not None:
                    cv2.imshow(worker.spec.name, frame)
                worker.maybe_print_stats(args.stats_interval)

            if not any_open:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    except KeyboardInterrupt:
        pass
    finally:
        for worker in workers:
            worker.close()
        cv2.destroyAllWindows()
        print("[dual-camera] released", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
