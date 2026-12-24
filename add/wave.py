#!/usr/bin/env python3
"""Continuous right-arm greeting gesture for the Apex robot.

The script is deliberately dry-run by default. Pass --execute to command the
real robot. It claims joint_cmd_mux input 4 (replay), streams timestamped
JointcmdArm commands, and restores the previous mux input when finished.
"""

import argparse
import math
import sys
import time
from collections.abc import Callable, Iterable
from typing import List, Optional

import numpy as np
from scipy.interpolate import BPoly, PPoly

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from std_msgs.msg import Int32

from grasp_core.communication.marvin_interfaces import load_marvin_interfaces


JointcmdArm, Jointfeedback, Int = load_marvin_interfaces()


# Current request-IK HOME joint positions, radians.  The old wave recording's
# P0 no longer matches the application's HOME target, so this was measured at
# the settled startup HOME on 2026-10-23. arm_positions is [left 7, right 7].
P0_HOME = [-2.9408797896, -1.2749169992, 1.6755090245, -2.3479754424,
           0.2397389098, -0.2999804958, -0.1416123093]
# Manually captured wave poses, radians.
P2_SIDE_A = [-1.8120288671, -1.1262941413, 1.4821815324, -2.0091112833,
             0.0065920078, -0.7538584864, 0.0090950796]
P3_SIDE_B = [-2.0868593419, -1.3476707585, 1.7603842748, -1.9003629245,
             0.3216823734, -1.1170814382, -0.5922643205]

LEFT_REPLAY_TOPIC = '/control/replay/joint_cmd_A'
RIGHT_REPLAY_TOPIC = '/control/replay/joint_cmd_B'
JOINT_FEEDBACK_TOPIC = '/info/joint_feedback'
INPUT_MODE_TOPIC = '/control/input_mode'
SET_INPUT_SERVICE = '/control/set_input'

REPLAY_INPUT = 4
REQUEST_IK_INPUT = 1
MAX_START_TO_WAVE_DELTA_RAD = 1.50
# The Cartesian HOME can settle at different joints than the historical
# capture: joint 6 differs by 0.308 rad; the user-confirmed H-key HOME on
# 2026-12-11 differed by 0.138 rad at joint 2 and 0.143 rad at joint 7.
# Allow a small margin for those joints while keeping the others tight.
# This is a start envelope only; return verification stays at 0.03 rad.
HOME_START_TOLERANCE_RAD = 0.12
HOME_START_TOLERANCES_RAD = (0.12, 0.19, 0.12, 0.12, 0.12, 0.35, 0.19)
STATIONARY_VELOCITY_RAD_S = 0.02
STATIONARY_DURATION_SEC = 0.20
REPLAY_PRIME_SEC = 0.08
FINAL_HOME_TOLERANCE_RAD = 0.03
FINAL_HOME_TIMEOUT_SEC = 4.0
DEFAULT_MAX_VELOCITY_RAD_S = 1.00
DEFAULT_MAX_ACCELERATION_RAD_S2 = 3.00
WAVE_MIN_DURATION_SEC = 0.18
HOME_TRANSITION_MIN_DURATION_SEC = 1.00


class WaveStopped(RuntimeError):
    """Raised when the application requests a stop during the gesture."""


class WaveRecoveryRequired(WaveStopped):
    """The gesture stopped away from HOME and replay remains selected."""

    manual_recovery_required = True


def plan_wave(current: List[float], repetitions: int,
              max_velocity: float, max_acceleration: float) -> BPoly:
    """Build a bounded C2 trajectory through the captured poses.

    Same-direction joints pass through waypoints with nonzero velocity.
    Reversing joints have nonzero acceleration there, avoiding the flat
    stop imposed by independent minimum-jerk moves. Bezier control points
    stay within each segment's joint range, so interpolation cannot overshoot.
    """
    points = np.asarray(
        [current] + [pose for _ in range(repetitions)
                     for pose in (P2_SIDE_A, P3_SIDE_B)] + [current],
        dtype=float,
    )
    delta = np.diff(points, axis=0)
    distance = np.max(np.abs(delta), axis=1)
    minimum = np.full(len(delta), WAVE_MIN_DURATION_SEC)
    minimum[[0, -1]] = HOME_TRANSITION_MIN_DURATION_SEC
    durations = np.maximum.reduce([
        minimum, distance / max_velocity,
        np.sqrt(2.0 * distance / max_acceleration),
    ])
    for _ in range(8):
        slopes = delta / durations[:, None]
        velocities = np.zeros_like(points)
        accelerations = np.zeros_like(points)
        for i in range(1, len(points) - 1):
            before, after = slopes[i - 1], slopes[i]
            forward = before * after > 0.0
            # Harmonic mean is at most twice the smaller adjacent slope.
            velocities[i, forward] = (
                2.0 * before[forward] * after[forward]
                / (before[forward] + after[forward])
            )
            reverse = before * after < 0.0
            accelerations[i, reverse] = (
                4.0 * np.sign(after[reverse]) * np.minimum(
                    np.abs(delta[i - 1, reverse]) / durations[i - 1] ** 2,
                    np.abs(delta[i, reverse]) / durations[i] ** 2,
                )
            )
        knots = np.concatenate(([0.0], np.cumsum(durations)))
        curve = BPoly.from_derivatives(
            knots, [[p, v, a] for p, v, a in
                    zip(points, velocities, accelerations)],
        )
        # Find true derivative extrema, including interior extrema. Stretch
        # individual segments first so a short reversal cannot slow all of
        # the HOME transition. Rebuild derivatives after changing durations.
        scales = np.ones(len(durations))
        for joint in range(points.shape[1]):
            polynomial = PPoly.from_bernstein_basis(
                BPoly(curve.c[:, :, joint], knots)
            )
            for order, limit in ((1, max_velocity), (2, max_acceleration)):
                derivative = polynomial.derivative(order)
                roots = derivative.derivative().roots(extrapolate=False)
                roots = roots[np.isfinite(roots)]
                for i, (start, end) in enumerate(zip(knots, knots[1:])):
                    times = np.concatenate(([start, end], roots[
                        (roots > start) & (roots < end)
                    ]))
                    peak = float(np.max(np.abs(derivative(times))))
                    scales[i] = max(scales[i], (peak / limit) ** (1.0 / order))
        if np.max(scales) <= 1.0 + 1e-6:
            break
        durations *= scales
    # The final uniform stretch guarantees both limits even if local timing
    # refinement reaches its iteration cap. It preserves the geometric path.
    return BPoly(curve.c, knots * float(np.max(scales)))


class WaveGreeting(Node):
    def __init__(
        self,
        rate_hz: float,
        *,
        stop_requested: Callable[[], bool] | None = None,
    ):
        super().__init__('wave_greeting')
        self.rate_hz = rate_hz
        self.stop_requested = stop_requested or (lambda: False)
        self.feedback: Optional[Jointfeedback] = None
        self.feedback_sequence = 0
        self.input_mode: Optional[int] = None
        self.required_input_mode: int | None = None
        self.left_hold_pose: List[float] | None = None
        self.missing_interfaces: List[str] = []

        self.left_cmd_pub = self.create_publisher(
            JointcmdArm, LEFT_REPLAY_TOPIC, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(
            JointcmdArm, RIGHT_REPLAY_TOPIC, qos_profile_sensor_data)
        self.feedback_sub = self.create_subscription(
            Jointfeedback, JOINT_FEEDBACK_TOPIC, self._feedback_cb,
            qos_profile_sensor_data)

        latched_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.mode_sub = self.create_subscription(
            Int32, INPUT_MODE_TOPIC, self._mode_cb, latched_qos)
        self.mode_client = self.create_client(Int, SET_INPUT_SERVICE)

    def _feedback_cb(self, msg: Jointfeedback) -> None:
        self.feedback = msg
        self.feedback_sequence += 1

    def _mode_cb(self, msg: Int32) -> None:
        self.input_mode = int(msg.data)

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and rclpy.ok():
            self.raise_if_stopped()
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.feedback is not None and len(self.feedback.arm_positions) == 14
                    and len(self.feedback.arm_velocities) == 14
                    and self.input_mode is not None
                    and self.mode_client.service_is_ready()
                    and self.left_cmd_pub.get_subscription_count() > 0
                    and self.cmd_pub.get_subscription_count() > 0):
                return True
        missing = []
        if self.feedback is None:
            missing.append(JOINT_FEEDBACK_TOPIC)
        elif len(self.feedback.arm_positions) != 14:
            missing.append(
                f'14-element joint feedback (got {len(self.feedback.arm_positions)})')
        elif len(self.feedback.arm_velocities) != 14:
            missing.append(
                f'14-element joint velocity feedback '
                f'(got {len(self.feedback.arm_velocities)})')
        if self.input_mode is None:
            missing.append(INPUT_MODE_TOPIC)
        if not self.mode_client.service_is_ready():
            missing.append(SET_INPUT_SERVICE)
        if self.left_cmd_pub.get_subscription_count() <= 0:
            missing.append(f'{LEFT_REPLAY_TOPIC} subscriber')
        if self.cmd_pub.get_subscription_count() <= 0:
            missing.append(f'{RIGHT_REPLAY_TOPIC} subscriber')
        self.missing_interfaces = missing
        self.get_logger().error('Missing: ' + ', '.join(missing))
        return False

    def raise_if_stopped(self) -> None:
        if self.stop_requested():
            raise WaveStopped("wave stopped by application")
        if (self.required_input_mode is not None
                and self.input_mode != self.required_input_mode):
            raise WaveStopped(
                "wave stopped: mux input changed externally "
                f"to {self.input_mode}"
            )

    def set_input(
        self,
        mode: int,
        timeout: float = 3.0,
        *,
        keepalive_pose: Iterable[float] | None = None,
    ) -> bool:
        if not self.mode_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().error(f'{SET_INPUT_SERVICE} is unavailable')
            return False
        request = Int.Request()
        request.data = mode
        future = self.mode_client.call_async(request)
        deadline = time.monotonic() + timeout
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            self.raise_if_stopped()
            if keepalive_pose is not None:
                self.publish_pose(keepalive_pose)
            rclpy.spin_once(self, timeout_sec=0.05)
        if keepalive_pose is not None:
            self.publish_pose(keepalive_pose)
        if not future.done():
            self.get_logger().error(f'set_input({mode}) timed out')
            return False
        response = future.result()
        if response is None or not response.success:
            message = '' if response is None else response.message
            self.get_logger().error(f'set_input({mode}) failed: {message}')
            return False
        return True

    def wait_for_input_mode(
        self,
        mode: int,
        *,
        timeout: float = 1.0,
        keepalive_pose: Iterable[float] | None = None,
    ) -> bool:
        """Wait for the latched mux echo while holding a no-jump command."""
        deadline = time.monotonic() + timeout
        period = 1.0 / self.rate_hz
        while rclpy.ok() and time.monotonic() < deadline:
            self.raise_if_stopped()
            if keepalive_pose is not None:
                self.publish_pose(keepalive_pose)
            rclpy.spin_once(self, timeout_sec=min(period, 0.02))
            if self.input_mode == mode:
                return True
        return False

    def wait_for_safe_home_start(
        self,
        timeout: float = 3.0,
    ) -> tuple[List[float], List[float]]:
        """Require both arms still and the right arm at current app HOME."""
        deadline = time.monotonic() + timeout
        stable_since: float | None = None
        last_sequence = -1
        refusal = "wave refused: right arm did not remain stationary at HOME"
        while rclpy.ok() and time.monotonic() < deadline:
            self.raise_if_stopped()
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.feedback is None or self.feedback_sequence == last_sequence:
                continue
            last_sequence = self.feedback_sequence
            all_positions = list(self.feedback.arm_positions)
            all_velocities = list(self.feedback.arm_velocities)
            if len(all_positions) != 14 or len(all_velocities) != 14:
                raise RuntimeError("wave refused: expected 14 arm positions and velocities")
            if not all(math.isfinite(value)
                       for value in all_positions + all_velocities):
                raise RuntimeError("non-finite arm joint feedback")
            left_positions = all_positions[:7]
            positions = all_positions[7:14]

            home_errors = [abs(actual - expected)
                           for actual, expected in zip(positions, P0_HOME)]
            max_home_error = max(home_errors)
            outside_home = [i for i, (error, limit) in enumerate(
                zip(home_errors, HOME_START_TOLERANCES_RAD)
            ) if error > limit]
            if outside_home:
                joint = max(outside_home, key=lambda i: home_errors[i])
                refusal = (
                    "wave refused: right arm is not at HOME "
                    f"(joint {joint + 1} error={home_errors[joint]:.3f}rad, "
                    f"limit={HOME_START_TOLERANCES_RAD[joint]:.3f}rad)"
                )
                stable_since = None
                continue

            refusal = "wave refused: right arm did not remain stationary at HOME"

            wave_errors = [abs(actual - expected)
                           for actual, expected in zip(positions, P2_SIDE_A)]
            max_wave_delta = max(wave_errors)
            if max_wave_delta > MAX_START_TO_WAVE_DELTA_RAD:
                joint = wave_errors.index(max_wave_delta) + 1
                raise RuntimeError(
                    "wave refused: measured HOME is too far from first wave pose "
                    f"(joint {joint} delta={max_wave_delta:.3f}rad, "
                    f"limit={MAX_START_TO_WAVE_DELTA_RAD:.3f}rad)"
                )

            # Mux selection is shared by both arms. The left arm will be held
            # on its measured pose, so it must also be stationary at takeover.
            max_speed = max(abs(value) for value in all_velocities)
            if max_speed <= STATIONARY_VELOCITY_RAD_S:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= STATIONARY_DURATION_SEC:
                    self.get_logger().info(
                        "Stationary measured HOME confirmed: "
                        f"home_error={max_home_error:.4f}rad "
                        f"start_to_wave={max_wave_delta:.4f}rad "
                        f"max_speed={max_speed:.4f}rad/s"
                    )
                    return left_positions, positions
            else:
                stable_since = None
        raise RuntimeError(refusal)

    def hold_until_measured_target(
        self,
        target: List[float],
        *,
        tolerance: float,
        timeout: float,
    ) -> None:
        """Keep commanding a target until feedback confirms it is stationary."""
        deadline = time.monotonic() + timeout
        stable_since: float | None = None
        last_sequence = -1
        period = 1.0 / self.rate_hz
        while rclpy.ok() and time.monotonic() < deadline:
            self.raise_if_stopped()
            self.publish_pose(target)
            rclpy.spin_once(self, timeout_sec=0.0)
            if (self.feedback is not None
                    and self.feedback_sequence != last_sequence):
                last_sequence = self.feedback_sequence
                all_positions = list(self.feedback.arm_positions)
                all_velocities = list(self.feedback.arm_velocities)
                right_error = max(
                    abs(actual - expected)
                    for actual, expected in zip(all_positions[7:14], target)
                )
                left_error = (
                    max(
                        abs(actual - expected)
                        for actual, expected in zip(
                            all_positions[:7], self.left_hold_pose,
                        )
                    )
                    if self.left_hold_pose is not None
                    else 0.0
                )
                max_error = max(left_error, right_error)
                max_speed = max(abs(value) for value in all_velocities)
                if (max_error <= tolerance
                        and max_speed <= STATIONARY_VELOCITY_RAD_S):
                    stable_since = stable_since or time.monotonic()
                    if time.monotonic() - stable_since >= STATIONARY_DURATION_SEC:
                        return
                else:
                    stable_since = None
            time.sleep(period)
        raise RuntimeError(
            "right arm did not settle at its measured starting HOME pose"
        )

    def publish_pose(self, positions: Iterable[float]) -> None:
        stamp = self.get_clock().now().to_msg()
        if self.left_hold_pose is not None:
            left_msg = JointcmdArm()
            left_msg.header.stamp = stamp
            left_msg.positions = list(self.left_hold_pose)
            self.left_cmd_pub.publish(left_msg)
        right_msg = JointcmdArm()
        right_msg.header.stamp = stamp
        right_msg.positions = list(positions)
        self.cmd_pub.publish(right_msg)

    def hold(self, pose: List[float], duration: float) -> None:
        deadline = time.monotonic() + duration
        period = 1.0 / self.rate_hz
        while rclpy.ok() and time.monotonic() < deadline:
            self.raise_if_stopped()
            self.publish_pose(pose)
            rclpy.spin_once(self, timeout_sec=0.0)
            time.sleep(period)

    def follow_trajectory(self, curve: BPoly) -> None:
        duration = float(curve.x[-1])
        self.get_logger().info(f'Continuous wave duration: {duration:.2f} s')
        begin = time.monotonic()
        period = 1.0 / self.rate_hz
        next_tick = begin
        while rclpy.ok():
            self.raise_if_stopped()
            elapsed = min(time.monotonic() - begin, duration)
            self.publish_pose(curve(elapsed).tolist())
            rclpy.spin_once(self, timeout_sec=0.0)
            if elapsed >= duration:
                break
            # Account for publish/spin work rather than adding it to every
            # command period. Skip missed ticks instead of sending a burst.
            now = time.monotonic()
            next_tick = max(next_tick + period, now)
            time.sleep(max(0.0, next_tick - now))


def execute_wave(
    *,
    repetitions: int = 1,
    max_velocity: float = DEFAULT_MAX_VELOCITY_RAD_S,
    max_acceleration: float = DEFAULT_MAX_ACCELERATION_RAD_S2,
    rate_hz: float = 100.0,
    stop_requested: Callable[[], bool] | None = None,
    on_motion_start: Callable[[], object] | None = None,
    before_home_check: Callable[[], object] | None = None,
) -> str:
    """Execute the captured right-arm wave inside an existing ROS process.

    The caller owns ``rclpy`` initialization/shutdown.  This makes the gesture
    usable by the main application's serialized robot-action worker without
    disturbing the request-IK node's ROS context.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    for name, value in (("rate_hz", rate_hz),
                        ("max_velocity", max_velocity),
                        ("max_acceleration", max_acceleration)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0")
    if not rclpy.ok():
        raise RuntimeError("ROS2 is not initialized")

    node = WaveGreeting(rate_hz, stop_requested=stop_requested)
    previous_mode: Optional[int] = None
    replay_claimed = False
    safe_to_restore = False
    try:
        if not node.wait_until_ready():
            missing = ", ".join(node.missing_interfaces) or "unknown interface"
            raise RuntimeError(
                f"required ROS interface unavailable: {missing}"
            )
        # Interface discovery can run while request-IK finishes thanks/HOME.
        # The caller releases this gate only after those motions complete.
        if before_home_check is not None:
            before_home_check()
        previous_mode = node.input_mode
        if previous_mode != REQUEST_IK_INPUT:
            raise RuntimeError(
                "wave refused: expected request-IK mux input "
                f"{REQUEST_IK_INPUT}, got {previous_mode}"
            )
        left_hold, current = node.wait_for_safe_home_start()
        curve = plan_wave(current, repetitions, max_velocity, max_acceleration)
        node.left_hold_pose = left_hold
        node.get_logger().info(f'Current mux input: {previous_mode}')

        # Finish feedback checks and planning before starting the farewell.
        # Wait for earlier audio while request-IK still holds HOME, before
        # claiming replay for the wave.
        if on_motion_start is not None:
            on_motion_start()

        # Prime DDS discovery/queues with the exact measured pose. The mux
        # currently drops inactive-source samples, so keep publishing the same
        # pose while the service switches and until mode=4 is echoed.
        node.hold(current, REPLAY_PRIME_SEC)
        if not node.set_input(REPLAY_INPUT, keepalive_pose=current):
            raise RuntimeError(f"failed to select replay mux input {REPLAY_INPUT}")
        replay_claimed = previous_mode != REPLAY_INPUT
        if not node.wait_for_input_mode(REPLAY_INPUT, keepalive_pose=current):
            raise RuntimeError("replay mux input was not confirmed")
        node.required_input_mode = REPLAY_INPUT
        safe_to_restore = True
        node.hold(current, REPLAY_PRIME_SEC)

        safe_to_restore = False
        node.follow_trajectory(curve)

        # Return to the exact measured starting configuration, not the nominal
        # capture, then verify the hardware is settled before handing mux back.
        node.hold_until_measured_target(
            current,
            tolerance=FINAL_HOME_TOLERANCE_RAD,
            timeout=FINAL_HOME_TIMEOUT_SEC,
        )
        safe_to_restore = True
        status = f"Right-arm wave completed (repetitions={repetitions})"
        node.get_logger().info(status)
        return status
    except (Exception, KeyboardInterrupt) as exc:
        if replay_claimed and not safe_to_restore and node.input_mode == REPLAY_INPUT:
            raise WaveRecoveryRequired(
                f"{exc}; mux remains on replay because the arm is away from HOME"
            ) from exc
        raise
    finally:
        # Hand mux back only while the arm is still/again at the measured HOME.
        # Away from HOME, an old IK target could cause an abrupt return.
        # Ignore the application stop callback only for this safe cleanup.
        node.stop_requested = lambda: False
        node.required_input_mode = None
        if (previous_mode is not None
                and (not replay_claimed or safe_to_restore)
                and node.mode_client.service_is_ready()):
            if node.set_input(previous_mode):
                node.get_logger().info(f'Restored mux input to {previous_mode}')
            else:
                node.get_logger().error(
                    f'Failed to restore mux input to {previous_mode}'
                )
        elif replay_claimed and node.input_mode == REPLAY_INPUT:
            node.get_logger().error(
                "Wave stopped away from HOME; leaving mux on replay to avoid "
                "an abrupt jump to a stale command. Recover the arm manually."
            )
        elif replay_claimed:
            node.get_logger().error(
                f"Wave mux was taken externally by input {node.input_mode}; "
                "not overriding that selection."
            )
        node.destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true',
                        help='actually command the real robot')
    parser.add_argument('--repetitions', type=int, default=1,
                        help='number of P2/P3 wave repetitions')
    parser.add_argument(
        '--max-velocity', type=float, default=DEFAULT_MAX_VELOCITY_RAD_S,
        help='conservative joint velocity limit, rad/s',
    )
    parser.add_argument(
        '--max-acceleration', type=float,
        default=DEFAULT_MAX_ACCELERATION_RAD_S2,
        help='conservative joint acceleration limit, rad/s^2',
    )
    parser.add_argument('--rate', type=float, default=100.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repetitions < 1:
        print('repetitions must be >= 1', file=sys.stderr)
        return 2

    print('Planned gesture: measured HOME -> '
          f'(P2 -> P3) x{args.repetitions} -> measured HOME, continuous')
    print(f'Limits: velocity={args.max_velocity} rad/s, '
          f'acceleration={args.max_acceleration} rad/s^2')
    if not args.execute:
        print('DRY RUN ONLY. Add --execute to move the real robot.')
        return 0

    rclpy.init()
    try:
        execute_wave(
            repetitions=args.repetitions,
            max_velocity=args.max_velocity,
            max_acceleration=args.max_acceleration,
            rate_hz=args.rate,
        )
        return 0
    except (KeyboardInterrupt, WaveStopped):
        print(
            'Interrupted: stopped streaming immediately; robot was not auto-moved home',
            file=sys.stderr,
        )
        return 130
    except RuntimeError as exc:
        print(f'Wave failed: {exc}', file=sys.stderr)
        return 1
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
