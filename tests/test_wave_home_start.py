"""Verify wave entry, continuous trajectory and streaming without hardware."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def wave(monkeypatch):
    ros = SimpleNamespace(ok=lambda: True)
    monkeypatch.setitem(sys.modules, 'rclpy', ros)
    monkeypatch.setitem(sys.modules, 'rclpy.node', SimpleNamespace(Node=object))
    monkeypatch.setitem(sys.modules, 'rclpy.qos', SimpleNamespace(
        DurabilityPolicy=object, HistoryPolicy=object, QoSProfile=object,
        ReliabilityPolicy=object, qos_profile_sensor_data=None,
    ))
    monkeypatch.setitem(sys.modules, 'std_msgs.msg', SimpleNamespace(Int32=object))
    monkeypatch.setitem(sys.modules, 'grasp_core.communication.marvin_interfaces',
                        SimpleNamespace(load_marvin_interfaces=lambda: (object,) * 3))
    spec = importlib.util.spec_from_file_location(
        'wave_under_test', Path(__file__).resolve().parents[1] / 'add/wave.py',
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_gate(wave, monkeypatch, samples):
    node = wave.WaveGreeting.__new__(wave.WaveGreeting)
    node.feedback = None
    node.feedback_sequence = 0
    node.stop_requested = lambda: False
    node.required_input_mode = None
    node.get_logger = Mock(return_value=Mock())
    elapsed = [0.0]
    index = [0]

    def spin(*args, **kwargs):
        elapsed[0] += 0.05
        positions, velocities = samples[min(index[0], len(samples) - 1)]
        node.feedback = SimpleNamespace(arm_positions=positions, arm_velocities=velocities)
        node.feedback_sequence += 1
        index[0] += 1

    monkeypatch.setattr(wave, 'time', SimpleNamespace(monotonic=lambda: elapsed[0]))
    wave.rclpy.spin_once = spin
    result = node.wait_for_safe_home_start(timeout=1.0)
    return result, elapsed[0]


def sample(wave, joint=5, delta=0.0, speed=0.0):
    positions = [0.0] * 7 + list(wave.P0_HOME)
    positions[7 + joint] += delta
    return positions, [speed] * 14


@pytest.mark.parametrize('delta', [0.0, 0.308, -0.308])
def test_measured_home_is_accepted_and_preserved(wave, monkeypatch, delta):
    positions, velocities = sample(wave, delta=delta)
    result, elapsed = run_gate(wave, monkeypatch, [(positions, velocities)])
    assert result == (positions[:7], positions[7:])
    assert elapsed >= wave.STATIONARY_DURATION_SEC


def test_confirmed_december_home_is_accepted_and_preserved(wave, monkeypatch):
    right = [-2.8830934550, -1.4128891168, 1.7289650592, -2.3733705476,
             0.2217437472, -0.1652780409, 0.0016061258]
    positions = [0.0] * 7 + right
    result, _ = run_gate(wave, monkeypatch, [(positions, [0.001] * 14)])
    assert result == (positions[:7], right)


@pytest.mark.parametrize('joint,delta', [
    (1, 0.183), (1, -0.183), (6, 0.181), (6, -0.181),
])
def test_measured_joint_offset_is_accepted(wave, monkeypatch, joint, delta):
    positions, velocities = sample(wave, joint=joint, delta=delta)
    result, _ = run_gate(wave, monkeypatch, [(positions, velocities)])
    assert result == (positions[:7], positions[7:])


@pytest.mark.parametrize('joint,delta', [
    (5, 0.36), (0, 0.13), (2, 0.13), (3, 0.13), (4, 0.13),
    (1, 0.191), (1, -0.191), (6, 0.191), (6, -0.191),
])
def test_outside_home_still_rejected(wave, monkeypatch, joint, delta):
    with pytest.raises(RuntimeError, match=f'joint {joint + 1} error='):
        run_gate(wave, monkeypatch, [sample(wave, joint=joint, delta=delta)])


def test_home_can_converge_during_wait(wave, monkeypatch):
    good = sample(wave, delta=0.308)
    result, elapsed = run_gate(wave, monkeypatch, [sample(wave, delta=0.4)] * 4 + [good])
    assert result[1] == good[0][7:]
    assert elapsed >= 0.4


def test_moving_arms_still_rejected(wave, monkeypatch):
    with pytest.raises(RuntimeError, match='did not remain stationary'):
        run_gate(wave, monkeypatch, [sample(wave, delta=0.308, speed=0.03)])


@pytest.mark.parametrize('invalid', ['nan', 'short'])
def test_invalid_feedback_rejected(wave, monkeypatch, invalid):
    positions, velocities = sample(wave)
    if invalid == 'nan':
        positions[12] = float('nan')
    else:
        velocities.pop()
    with pytest.raises(RuntimeError, match='non-finite|expected 14'):
        run_gate(wave, monkeypatch, [(positions, velocities)])


@pytest.mark.parametrize('repetitions', [1, 2, 5])
@pytest.mark.parametrize('limits', [(1.0, 3.0), (0.4, 0.8), (2.0, 5.0)])
def test_continuous_wave_stays_in_joint_ranges_and_motion_limits(
    wave, repetitions, limits,
):
    import numpy as np

    velocity, acceleration = limits
    home = list(wave.P0_HOME)
    home[5] += 0.308
    curve = wave.plan_wave(home, repetitions, velocity, acceleration)
    points = np.array([home] + [pose for _ in range(repetitions)
                               for pose in (wave.P2_SIDE_A, wave.P3_SIDE_B)] + [home])
    np.testing.assert_allclose(curve(curve.x), points, atol=1e-12)
    for i, (start, end) in enumerate(zip(curve.x, curve.x[1:])):
        values = curve(np.linspace(start, end, 1001))
        assert np.all(values >= np.minimum(points[i], points[i + 1]) - 1e-12)
        assert np.all(values <= np.maximum(points[i], points[i + 1]) + 1e-12)
        assert end - start >= wave.WAVE_MIN_DURATION_SEC
    times = np.linspace(0.0, curve.x[-1], 20001)
    assert np.max(np.abs(curve(times, nu=1))) <= velocity * (1.0 + 1e-10)
    assert np.max(np.abs(curve(times, nu=2))) <= acceleration * (1.0 + 1e-10)
    for order in (1, 2):
        np.testing.assert_allclose(curve([0, curve.x[-1]], nu=order), 0, atol=1e-12)
        for knot in curve.x[1:-1]:
            np.testing.assert_allclose(
                curve(knot - 1e-7, nu=order), curve(knot + 1e-7, nu=order),
                atol=2e-5,
            )
    # Each interior pose has motion through it or immediate acceleration
    # into the reversal, rather than a zero-velocity/zero-acceleration dwell.
    for knot in curve.x[1:-1]:
        assert (np.max(np.abs(curve(knot, nu=1))) > 1e-3
                or np.max(np.abs(curve(knot, nu=2))) > 1e-3)


def test_continuous_wave_is_faster_than_independent_moves(wave):
    for repetitions in (1, 2, 5):
        points = [wave.P0_HOME] + [pose for _ in range(repetitions)
                                  for pose in (wave.P2_SIDE_A, wave.P3_SIDE_B)] + [wave.P0_HOME]
        # Previous implementation: independently stopped quintic segments,
        # followed by a 10 ms endpoint hold on every segment.
        previous_duration = 0.0
        for i, (a, b) in enumerate(zip(points, points[1:])):
            distance = max(abs(y - x) for x, y in zip(a, b))
            previous_duration += max(
                1.0 if i in (0, len(points) - 2) else 0.18,
                1.875 * distance, (5.774 * distance / 3.0) ** 0.5,
            ) + 0.01
        curve = wave.plan_wave(wave.P0_HOME, repetitions, 1.0, 3.0)
        assert curve.x[-1] < previous_duration


@pytest.mark.parametrize('name,value', [
    ('max_velocity', 0.0), ('max_acceleration', -1.0),
    ('rate_hz', float('nan')), ('max_velocity', float('inf')),
])
def test_invalid_motion_limits_are_rejected_before_ros(wave, name, value):
    with pytest.raises(ValueError, match=name):
        wave.execute_wave(**{name: value})


def test_goodbye_starts_after_wave_preparation_before_motion(wave, monkeypatch):
    events = []
    node = Mock(input_mode=wave.REQUEST_IK_INPUT)
    node.wait_until_ready.side_effect = lambda: events.append('interfaces') or True
    node.wait_for_safe_home_start.side_effect = lambda: (
        events.append('ready') or ([0.0] * 7, wave.P0_HOME)
    )
    monkeypatch.setattr(wave, 'WaveGreeting', Mock(return_value=node))
    monkeypatch.setattr(wave, 'plan_wave', lambda *args: events.append('planned'))
    node.set_input.side_effect = lambda *args, **kwargs: events.append('mux') or True
    node.follow_trajectory.side_effect = lambda curve: events.append('motion')

    wave.execute_wave(
        before_home_check=lambda: events.append('home_gate'),
        on_motion_start=lambda: events.append('goodbye'),
    )

    assert events[:7] == [
        'interfaces', 'home_gate', 'ready', 'planned', 'goodbye', 'mux', 'motion',
    ]


def test_cancelled_home_gate_prevents_replay_and_goodbye(wave, monkeypatch):
    node = Mock(input_mode=wave.REQUEST_IK_INPUT)
    monkeypatch.setattr(wave, 'WaveGreeting', Mock(return_value=node))
    goodbye = Mock()
    gate = Mock(side_effect=RuntimeError('STOPPED before post-thanks wave'))
    with pytest.raises(RuntimeError, match='STOPPED'):
        wave.execute_wave(before_home_check=gate, on_motion_start=goodbye)
    node.set_input.assert_not_called()
    node.follow_trajectory.assert_not_called()
    goodbye.assert_not_called()


@pytest.mark.parametrize('interrupt', [False, True])
def test_stream_has_fixed_cadence_exact_home_and_stop_support(wave, monkeypatch, interrupt):
    import numpy as np

    curve = wave.plan_wave(wave.P0_HOME, 1, 1.0, 3.0)
    node = wave.WaveGreeting.__new__(wave.WaveGreeting)
    node.rate_hz = 100.0
    node.required_input_mode = None
    node.stop_requested = lambda: interrupt and elapsed[0] >= 0.05
    node.get_logger = Mock(return_value=Mock())
    elapsed = [0.0]
    sent = []

    def publish(pose):
        sent.append((elapsed[0], pose))
        elapsed[0] += 0.002  # Simulate command publication work.

    node.publish_pose = publish
    monkeypatch.setattr(wave, 'time', SimpleNamespace(
        monotonic=lambda: elapsed[0],
        sleep=lambda duration: elapsed.__setitem__(0, elapsed[0] + duration),
    ))
    wave.rclpy.spin_once = lambda *args, **kwargs: None
    if interrupt:
        with pytest.raises(wave.WaveStopped):
            node.follow_trajectory(curve)
        assert sent[-1][0] < 0.05
    else:
        node.follow_trajectory(curve)
        np.testing.assert_allclose(sent[-1][1], wave.P0_HOME, atol=1e-12)
        assert sent[-1][0] <= curve.x[-1] + 0.01
    np.testing.assert_allclose(np.diff([t for t, _ in sent]), 0.01, atol=1e-12)
