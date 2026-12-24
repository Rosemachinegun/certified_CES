"""Tactile handover for the right gripper at 192.168.14.10.

Reuse Diamond Pack's workers and one-shot detector. The existing handover
skill owns the release command; this module never starts a gripper receiver.
"""

from __future__ import annotations

from argparse import Namespace
import math
import time
from urllib.parse import urlsplit

GRIPPER_HOST = "192.168.14.10"
TACTILE_IDS = (3, 4)
POLL_INTERVAL_SEC = 0.005


def _load_backend():
    # Keep SDK dependencies out of application startup and non-hardware tests.
    from diamond_pack import (
        PullReleaseDetector, TACTILE_SPECS, TactileWorker, make_tactile_args,
    )
    return PullReleaseDetector, TACTILE_SPECS, TactileWorker, make_tactile_args


class TactileHandover:
    """Read right-finger data; arm only after reaching the handover pose."""

    def __init__(self, args: Namespace, hand: str) -> None:
        server = getattr(
            args, "right_gripper_server" if getattr(args, "dual_gripper", False)
            else "gripper_server", "",
        )
        host = urlsplit(server if "://" in server else "//" + server).hostname
        if hand != "right" or host != GRIPPER_HOST:
            raise ValueError(
                f"Tactile handover requires right gripper at {GRIPPER_HOST}; "
                f"got hand={hand!r}, server={server!r}"
            )
        self.options = Namespace(
            backend="Flux", max_fps=120, force=False,
            pull_threshold=float(getattr(args, "tactile_pull_threshold", 0.2)),
            pull_settle_sec=float(getattr(args, "tactile_pull_settle_sec", 0.3)),
            pull_stale_sec=float(getattr(args, "tactile_pull_stale_sec", 0.3)),
        )
        for name in ("pull_threshold", "pull_settle_sec", "pull_stale_sec"):
            value = getattr(self.options, name)
            if not math.isfinite(value) or value < 0 or (
                name != "pull_settle_sec" and value == 0
            ):
                raise ValueError(f"Invalid tactile {name}: {value}")
        self.workers = []
        self.detector = None
        self.error: str | None = None
        self._last_state = None

    def __enter__(self):
        try:
            detector_type, specs, worker_type, make_args = _load_backend()
            self.detector = detector_type(self.options)
            for sensor_id in TACTILE_IDS:
                spec = specs[sensor_id]
                if urlsplit("//" + spec.remote_addr).hostname != GRIPPER_HOST:
                    raise ValueError(f"Wrong tactile endpoint: {spec.remote_addr}")
                worker = worker_type(spec, make_args(spec, self.options))
                self.workers.append(worker)
                worker.open()
        except Exception as exc:
            self.error = str(exc)
            self.close()
            print(f"[tactile-handover] unavailable: {exc}; use C/D or timeout", flush=True)
        return self

    def arm(self) -> None:
        if self.error is not None or self.detector is None:
            return
        self.detector.arm(TACTILE_IDS, time.monotonic())
        print(
            f"[tactile-handover] right={GRIPPER_HOST}, sensors=3,4; "
            "settling and building baseline; wait for ARMED before pulling",
            flush=True,
        )

    def poll(self) -> bool:
        if self.error is not None or self.detector is None:
            return False
        triggered = self.detector.update(
            {w.spec.sensor_id: w.latest_pull_snapshot() for w in self.workers},
            time.monotonic(),
        )
        # Do not delay release submission with terminal output on the trigger.
        if not triggered and self.detector.state != self._last_state:
            self._last_state = self.detector.state
            print(f"[tactile-handover] {self._last_state}", flush=True)
        return triggered

    def close(self) -> None:
        if self.detector is not None:
            self.detector.disarm()
        for worker in self.workers:
            try:
                worker.close()
            except Exception as exc:
                print(f"[tactile-handover] sensor close failed: {exc}", flush=True)
        self.workers.clear()

    def __exit__(self, exc_type, exc, traceback):
        self.close()
