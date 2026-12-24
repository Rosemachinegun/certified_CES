#!/usr/bin/env python3
"""相机读取 worker：每路远程相机一个后台线程，主线程只取最新帧。"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np

from .remote_camera import RemoteCameraCapture
from .viewer_config import CameraSpec


class CameraWorker:
    """管理单路远程相机的打开、后台读取、统计输出和释放。"""

    def __init__(self, spec: CameraSpec, args: argparse.Namespace):
        """保存相机配置并创建 RemoteCameraCapture。"""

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
        self.frame: np.ndarray | None = None
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.frames_this_interval = 0
        self.last_stats_time = time.monotonic()

    def open(self) -> None:
        """打开远程相机流并打印协商后的参数。"""

        self.cap.open()
        print(
            f"[{self.spec.name}] opened {self.cap.get('codec')} "
            f"{self.cap.get('width')}x{self.cap.get('height')}@{self.cap.get('fps')} "
            f"host={self.spec.host} device={self.cap.get('device')} "
            f"session={self.cap.get('session_id')}",
            flush=True,
        )

    def start(self, read_timeout: float) -> None:
        """启动后台读取线程。"""

        self.thread = threading.Thread(
            target=self._run,
            args=(read_timeout,),
            daemon=True,
        )
        self.thread.start()

    def _run(self, read_timeout: float) -> None:
        """循环读取相机帧，并只保留最新一帧给 UI 线程。"""

        while not self.stop_event.is_set() and self.cap.isOpened():
            ok, frame = self.cap.read(timeout=read_timeout)
            if not ok:
                self.error = self.cap.get("error")
                continue
            with self.frame_lock:
                self.frame = frame
            self.frames_this_interval += 1

    def latest_frame(self) -> np.ndarray | None:
        """返回最新帧的拷贝，避免 UI 线程和读取线程共享同一块内存。"""

        with self.frame_lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def maybe_print_stats(self, interval: float) -> None:
        """按固定间隔打印解码帧率和丢帧统计。"""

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
        """停止读取线程并释放远程相机资源。"""

        self.stop_event.set()
        self.cap.release()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)
