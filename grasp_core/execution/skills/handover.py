#!/usr/bin/env python3
"""Move a grasping tool to the voice-requested human handover pose."""

from __future__ import annotations

import argparse
import time
from threading import Event, Thread
from typing import Callable

import numpy as np

from add.thanks import execute_thanks, gesture_hand_for_grasp_hand
from add.tac import POLL_INTERVAL_SEC, TactileHandover
from add.voice import BLACK_BOX_KEYWORDS
from add.new_round import (
    NEW_ROUND_REQUESTED_STATUS,
    return_grasp_hand_home_slowly,
)
from grasp_core.communication.gripper_signal import send_gripper_signal
from grasp_core.core.math.hand import normalize_hand
from grasp_core.core.math.pose import PoseWaypoint, normalize_object_type
from grasp_core.execution.config import HOME_CONFIG
from grasp_core.execution.motion_executor import (
    RequestIkTargetPublisher,
    publish_home,
    publish_path,
    read_current_tool_pose,
    request_ik_publisher_unavailable_status,
)
from grasp_core.execution.result import SkillResult
from grasp_core.execution.skills.place import execute_fixed_place_after_grasp
from grasp_core.execution.stop_control import publisher_stop_requested


LEFT_HANDOVER_XYZ = (0.65, 0.253, 0.91)
BLACK_BOX_HANDOVER_LIFT_M = 0.26
DEFAULT_HANDOVER_LIFT_M = 0.05
POST_RELEASE_HOLD_SEC = 0.25
HANDOVER_CONFIRM_POLL_SEC = 0.1
HANDOVER_CONFIRM_TIMEOUT_SEC = 4.0


def _release_failed(status: str) -> bool:
    return any(
        token in status
        for token in (
            "Invalid gripper command",
            "Failed to send",
            "Gripper command failed",
            "ERR ",
            "failed exit_code=",
        )
    )


def handover_xyz_for_hand(hand: str) -> tuple[float, float, float]:
    """Mirror the requested left-tool pose across the robot's Y=0 plane."""
    x, left_y, z = LEFT_HANDOVER_XYZ
    return (x, left_y, z) if normalize_hand(hand) == "left" else (x, -left_y, z)


def execute_opening_wave_after_thanks(
    publisher: RequestIkTargetPublisher,
    grasp_hand: str,
    *,
    on_motion_start: Callable[[], object] | None = None,
    before_home_check: Callable[[], object] | None = None,
) -> str:
    """Run the calibrated opening wave after both arms have returned HOME."""
    grasp_hand = normalize_hand(grasp_hand)
    if grasp_hand != "right":
        if before_home_check is not None:
            before_home_check()
        if on_motion_start is not None:
            on_motion_start()
        return (
            "Post-thanks wave skipped: wave.py is calibrated for the right "
            "arm, but the grasp hand was left"
        )

    # Import lazily: wave.py depends on ROS-only message packages, while the
    # handover module is also imported by non-ROS planning/unit-test code.
    from add.wave import execute_wave

    if on_motion_start is None and before_home_check is None:
        return execute_wave(stop_requested=publisher.stop_requested)
    kwargs = {"on_motion_start": on_motion_start}
    if before_home_check is not None:
        kwargs["before_home_check"] = before_home_check
    return execute_wave(stop_requested=publisher.stop_requested, **kwargs)


def execute_handover_after_grasp(
    publisher: RequestIkTargetPublisher | None,
    hand: str,
    args: argparse.Namespace,
    *,
    grasp_confirmed: bool,
    release_requested: Event,
    ready_event: Event,
    fallback_requested: Event | None = None,
    new_round_requested: Event | None = None,
    object_type: str | None = None,
    timeout_prompt: Callable[[], object] | None = None,
    goodbye_prompt: Callable[[], object] | None = None,
    tactile: TactileHandover | None = None,
    release_prompt: Callable[[], object] | None = None,
) -> SkillResult:
    """Move to handover; tactile/B releases, C falls back, D retries."""
    hand = normalize_hand(hand)
    if not bool(grasp_confirmed):
        status = f"{hand} handover blocked: grasp is not confirmed"
        return SkillResult(False, status)
    if publisher is None:
        return SkillResult(False, request_ik_publisher_unavailable_status(args))
    if publisher_stop_requested(publisher):
        return SkillResult(False, f"STOPPED before {hand} handover")

    start_position, start_orientation = read_current_tool_pose(publisher, hand)
    target_position = np.asarray(handover_xyz_for_hand(hand), dtype=np.float64)
    # Perception appends instance numbers (e.g. black box_0). Reuse all
    # voice aliases after removing that suffix and word separators.
    object_name = normalize_object_type(str(object_type or "")).replace("_", "")
    is_black_box = object_name in {
        normalize_object_type(name).replace("_", "") for name in BLACK_BOX_KEYWORDS
    }
    count = 0
    if is_black_box:
        lift_position = np.asarray(start_position, dtype=np.float64).copy()
        lift_position[2] += BLACK_BOX_HANDOVER_LIFT_M
        print(
            f"[handover] {hand} black box vertical lift {BLACK_BOX_HANDOVER_LIFT_M:.2f} m: "
            f"{tuple(float(v) for v in start_position)} -> "
            f"{tuple(float(v) for v in lift_position)}",
            flush=True,
        )
        # Publish separately: Bezier control points are not reached poses.
        # This segment must finish before any lateral handover motion.
        count += publish_path(
            publisher,
            hand,
            [(lift_position, start_orientation)],
            args,
            start_position_xyz=start_position,
            start_orientation_xyzw=start_orientation,
            min_steps=1,
            # Give the arm time to follow the lift before sending handover.
            final_hold_sec=0.01,
            terminal_slowdown=True,
        )
        if publisher_stop_requested(publisher):
            return SkillResult(False, f"STOPPED during {hand} handover lift")
        print(
            f"[handover] {hand} black box lifted trajectory start: "
            f"{tuple(float(v) for v in lift_position)} "
            f"-> handover "
            f"{tuple(float(v) for v in target_position)}",
            flush=True,
        )
        # Use the lifted grasp position as the new handover planning start.
        start_position = lift_position.copy()
        safe_z = float(start_position[2])
    else:
        safe_z = max(
            float(start_position[2]) + DEFAULT_HANDOVER_LIFT_M,
            float(target_position[2]) + DEFAULT_HANDOVER_LIFT_M,
        )
    lift_position = np.asarray(start_position, dtype=np.float64).copy()
    lift_position[2] = safe_z
    approach_position = target_position.copy()
    approach_position[2] = safe_z
    waypoints: list[PoseWaypoint] = [
        (lift_position, start_orientation),
        (approach_position, start_orientation),
        (target_position, start_orientation),
    ]
    count += publish_path(
        publisher,
        hand,
        waypoints,
        args,
        start_position_xyz=start_position,
        start_orientation_xyzw=start_orientation,
        min_steps=1,
        final_hold_sec=0.0,
        terminal_slowdown=True,
        direct_bezier=True,
    )
    if publisher_stop_requested(publisher):
        return SkillResult(False, f"STOPPED during {hand} handover")

    # Read the idle arm before B is accepted.  After B, both motion streams
    # only publish poses, so the ROS feedback reader is never driven from two
    # threads at once.
    thanks_start_pose = None
    thanks_preflight_error: Exception | None = None
    try:
        thanks_start_pose = read_current_tool_pose(
            publisher, gesture_hand_for_grasp_hand(hand)
        )
    except Exception as exc:  # Handover itself must remain available.
        thanks_preflight_error = exc
        print(f"[handover] thank-you preflight failed: {exc}", flush=True)

    if tactile is not None:
        tactile.arm()
    ready_event.set()
    print(
        f"[handover] {hand} reached handover pose; "
        f"{'pull after tactile ARMED to release' if tactile is not None else 'press B to release'}, "
        "C for fallback Place, or D to retry the grasp",
        flush=True,
    )
    release_source = "B"
    confirm_deadline = time.monotonic() + HANDOVER_CONFIRM_TIMEOUT_SEC
    poll_interval = POLL_INTERVAL_SEC if tactile is not None else HANDOVER_CONFIRM_POLL_SEC
    while not release_requested.wait(timeout=poll_interval):
        if publisher_stop_requested(publisher):
            return SkillResult(False, f"STOPPED while {hand} awaited handover release")
        if new_round_requested is not None and new_round_requested.is_set():
            ready_event.clear()
            home_status = return_grasp_hand_home_slowly(
                publisher,
                hand,
                args,
                start_pose=(target_position, start_orientation),
            )
            release_status = send_gripper_signal("release", args, hand=hand)
            if _release_failed(release_status):
                status = f"{hand} new-round release failed: {release_status}"
                print(f"[handover] {status}", flush=True)
                return SkillResult(False, status)
            status = (
                f"{NEW_ROUND_REQUESTED_STATUS} hand={hand}; "
                f"returned HOME and opened gripper; "
                f"{home_status}; release={release_status}"
            )
            print(f"[handover] {status}", flush=True)
            return SkillResult(True, status)
        forced_fallback = (
            fallback_requested is not None and fallback_requested.is_set()
        )
        if forced_fallback or time.monotonic() >= confirm_deadline:
            ready_event.clear()
            fallback_reason = (
                "requested by C"
                if forced_fallback
                else f"timed out after {HANDOVER_CONFIRM_TIMEOUT_SEC:g}s"
            )
            print(
                f"[handover] fallback {fallback_reason}; "
                "playing no-handover prompt",
                flush=True,
            )
            if timeout_prompt is not None:
                timeout_prompt()
            if publisher_stop_requested(publisher):
                return SkillResult(False, f"STOPPED before {hand} fallback Place")
            place_result = execute_fixed_place_after_grasp(
                publisher,
                hand,
                args,
                grasp_confirmed=True,
                object_type=object_type,
                target_count=1,
            )
            return SkillResult(
                place_result.ok,
                f"{hand} handover {fallback_reason}; fallback Place: "
                f"{place_result.status}",
            )

        if tactile is not None and tactile.poll():
            if publisher_stop_requested(publisher):
                return SkillResult(False, f"STOPPED before {hand} tactile release")
            if ((fallback_requested is not None and fallback_requested.is_set())
                    or (new_round_requested is not None and new_round_requested.is_set())):
                continue
            release_source = "tactile"
            release_requested.set()
            break

    ready_event.clear()
    if publisher_stop_requested(publisher):
        return SkillResult(False, f"STOPPED before {hand} handover release")
    release_status = send_gripper_signal("release", args, hand=hand)
    if _release_failed(release_status):
        status = f"{hand} handover release failed: {release_status}"
        print(f"[handover] {status}", flush=True)
        return SkillResult(False, status)

    thanks_result: list[str] = []
    thanks_prompt_started = Event()
    goodbye_status = "Goodbye prompt unavailable"
    wave_status = "Post-thanks wave unavailable"
    motion_ready = Event()
    motion_cancelled = Event()

    def start_thanks_prompt() -> None:
        if release_prompt is None or thanks_prompt_started.is_set():
            return
        thanks_prompt_started.set()
        try:
            release_prompt()
        except Exception as exc:
            print(f"[handover] reply-thanks prompt failed: {exc}", flush=True)

    def start_goodbye() -> None:
        nonlocal goodbye_status
        if goodbye_prompt is None:
            return
        try:
            goodbye_status = str(goodbye_prompt())
        except Exception as exc:
            goodbye_status = f"Goodbye prompt failed: {exc}"
            print(f"[handover] {goodbye_status}", flush=True)

    def wait_for_motion() -> None:
        while not motion_ready.wait(timeout=0.05):
            if publisher_stop_requested(publisher):
                raise RuntimeError("STOPPED before post-thanks wave")
        if motion_cancelled.is_set() or publisher_stop_requested(publisher):
            raise RuntimeError("STOPPED before post-thanks wave")
        # Also cover a skipped/failed thank-you gesture.
        start_thanks_prompt()

    def prepare_and_run_wave() -> None:
        nonlocal wave_status
        try:
            wave_status = execute_opening_wave_after_thanks(
                publisher, hand,
                before_home_check=wait_for_motion,
                on_motion_start=start_goodbye,
            )
        except Exception as exc:
            wave_status = f"Post-thanks wave failed: {exc}"
            print(f"[handover] {wave_status}", flush=True)

    def run_thanks() -> None:
        try:
            prompt_kwargs = (
                {"on_return_home": start_thanks_prompt}
                if release_prompt is not None else {}
            )
            thanks_result.append(execute_thanks(
                publisher,
                hand,
                args,
                start_pose=thanks_start_pose,
                **prompt_kwargs,
            ))
        except Exception as exc:  # Keep the released handover recoverable.
            status = f"thank-you skipped: {exc}"
            thanks_result.append(status)
            print(f"[handover] {status}", flush=True)

    thanks_thread: Thread | None = None
    if thanks_preflight_error is None and thanks_start_pose is not None:
        # Start the idle arm immediately after the B-confirmed release.  The
        # grasping arm independently follows its normal hold -> HOME path.
        thanks_thread = Thread(
            target=run_thanks,
            name=f"{gesture_hand_for_grasp_hand(hand)}-thanks",
        )
        thanks_thread.start()
    else:
        thanks_result.append(
            f"thank-you skipped: preflight failed: {thanks_preflight_error}"
        )

    # Discover wave interfaces while the two arms finish their IK motions.
    # This worker cannot claim replay until the gate above is released.
    wave_thread = Thread(target=prepare_and_run_wave, name="farewell-wave")
    wave_thread.start()

    home_status: str | None = None
    stopped_before_home = False
    try:
        time.sleep(POST_RELEASE_HOLD_SEC)
        if publisher_stop_requested(publisher):
            stopped_before_home = True
        else:
            # The grasping tool is still at the exact commanded handover pose,
            # so avoid a second feedback read while the other arm is moving.
            # Use the same configured HOME pose (including wrist tilt) as the
            # startup and manual H-key paths.
            home_args = HOME_CONFIG.apply_runtime_args(args, hand)
            home_status = publish_home(
                publisher,
                hand,
                HOME_CONFIG.position(hand),
                home_args,
                start_pose=(target_position, start_orientation),
                final_hold_sec=max(HOME_CONFIG.hold_sec, 0.0),
            )
    finally:
        if thanks_thread is not None:
            thanks_thread.join()
        if home_status is None or publisher_stop_requested(publisher):
            motion_cancelled.set()
        motion_ready.set()
        wave_thread.join()

    thanks_status = (
        thanks_result[0]
        if thanks_result
        else "thank-you failed: worker returned no status"
    )
    if stopped_before_home or publisher_stop_requested(publisher):
        status = f"{hand} handover released; {thanks_status}; STOPPED before HOME"
        print(f"[handover] {status}", flush=True)
        return SkillResult(False, status)

    assert home_status is not None

    status = (
        f"{hand} handover complete; "
        f"xyz=({target_position[0]:.3f},{target_position[1]:.3f},"
        f"{target_position[2]:.3f})m release_confirmed_by={release_source}; "
        f"release={release_status}; post_release_hold={POST_RELEASE_HOLD_SEC:.1f}s; "
        f"{thanks_status}; {home_status}; {goodbye_status}; {wave_status}; "
        f"waypoints={len(waypoints)} count={count}"
    )
    print(f"[handover] {status}", flush=True)
    return SkillResult(True, status)
