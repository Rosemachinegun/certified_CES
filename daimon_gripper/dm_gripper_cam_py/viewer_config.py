#!/usr/bin/env python3
"""双目查看器配置：集中定义相机参数和命令行参数。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraSpec:
    """单路远程相机连接信息。"""

    name: str
    host: str
    udp_port: int


def build_argparser() -> argparse.ArgumentParser:
    """构建双目查看器命令行参数。"""

    parser = argparse.ArgumentParser(
        description="Display left and right remote camera streams"
    )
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


def camera_specs_from_args(args: argparse.Namespace) -> list[CameraSpec]:
    """根据命令行参数生成左右相机配置。"""

    return [
        CameraSpec(args.left_window_name, args.left_host, args.left_udp_port),
        CameraSpec(args.right_window_name, args.right_host, args.right_udp_port),
    ]
