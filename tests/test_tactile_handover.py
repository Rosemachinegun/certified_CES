from argparse import Namespace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, ANY

import numpy as np
import pytest

import add.tac as tac
from diamond_pack import PullReleaseDetector, TACTILE_SPECS, make_tactile_args
import grasp_core.execution.skills.handover as handover
from grasp_core.execution.robot_skill_service import RobotActionService
from grasp_core.tools.flowpose_request_ik_app import GraspDemoApp, RuntimeState


def right_args(**overrides):
    values = dict(dual_gripper=True, right_gripper_server="192.168.14.10:55551")
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize("args,hand", [
    (right_args(), "left"),
    (right_args(right_gripper_server="192.168.10.11:55551"), "right"),
    (right_args(right_gripper_server="192.168.14.100:55551"), "right"),
    (Namespace(dual_gripper=False, gripper_server="192.168.10.11:55551"), "right"),
])
def test_wrong_hand_or_endpoint_rejected_before_hardware(args, hand, monkeypatch):
    backend = Mock(side_effect=AssertionError("hardware must not open"))
    monkeypatch.setattr(tac, "_load_backend", backend)
    with pytest.raises(ValueError, match="requires right gripper"):
        tac.TactileHandover(args, hand)
    backend.assert_not_called()


@pytest.fixture
def sensors(monkeypatch):
    clock = [10.0]
    workers = []

    class Worker:
        def __init__(self, spec, args):
            self.spec, self.args = spec, args
            self.snapshot = None
            self.open = Mock()
            self.close = Mock()
            workers.append(self)

        def latest_pull_snapshot(self):
            return self.snapshot

    monkeypatch.setattr(tac, "_load_backend", lambda: (
        PullReleaseDetector, TACTILE_SPECS, Worker, make_tactile_args,
    ))
    monkeypatch.setattr(tac.time, "monotonic", lambda: clock[0])
    return clock, workers


def test_only_right_sensors_fresh_baseline_and_one_shot(sensors):
    clock, workers = sensors
    zero = np.zeros((10, 10, 2))
    with tac.TactileHandover(right_args(), "right") as monitor:
        assert [w.spec.sensor_id for w in workers] == [3, 4]
        assert [w.args.remote_addr for w in workers] == [
            "192.168.14.10:50052", "192.168.14.10:50051",
        ]
        # Movement data cannot trigger before arrival/arming.
        for w in workers:
            w.snapshot = (0, clock[0], np.ones_like(zero))
        assert not monitor.poll()
        monitor.arm()
        assert not monitor.poll()
        for seq in range(8):
            clock[0] = 10.31 + seq * .02
            for w in workers:
                w.snapshot = (seq + 1, clock[0], zero.copy())
            assert not monitor.poll()
        assert monitor.detector.state == "ARMED"
        # A changed payload with a repeated sequence must be ignored.
        workers[0].snapshot = (8, clock[0], np.ones_like(zero))
        assert not monitor.poll()
        clock[0] += .02
        workers[0].snapshot = (9, clock[0], np.full_like(zero, .2))
        assert monitor.poll()
        assert not monitor.poll()
    for w in workers:
        w.close.assert_called_once_with()
    assert monitor.detector.state == "IDLE"


def test_missing_invalid_and_stale_data_never_release(sensors):
    clock, workers = sensors
    with tac.TactileHandover(right_args(), "right") as monitor:
        monitor.arm()
        clock[0] += 1
        assert not monitor.poll()
        workers[0].snapshot = (1, clock[0], np.full((10, 10, 2), np.nan))
        workers[1].snapshot = (1, clock[0] - 1, np.ones((10, 10, 2)))
        assert not monitor.poll()
        assert monitor.detector.state != "ARMED"


def test_backend_failure_cannot_trigger(monkeypatch):
    monkeypatch.setattr(tac, "_load_backend", Mock(side_effect=ImportError("no SDK")))
    with tac.TactileHandover(right_args(), "right") as monitor:
        monitor.arm()
        assert not monitor.poll()
        assert monitor.error == "no SDK"


def test_single_gripper_mode_still_requires_right_host(sensors):
    with tac.TactileHandover(
        Namespace(dual_gripper=False, gripper_server="192.168.14.10:55551"), "right",
    ) as monitor:
        assert [w.spec.sensor_id for w in monitor.workers] == [3, 4]


@pytest.fixture
def motion(monkeypatch):
    order = []
    pose = (np.array([.4, -.2, .7]), (0., 0., 0., 1.))
    monkeypatch.setattr(handover, "read_current_tool_pose", Mock(return_value=pose))
    monkeypatch.setattr(handover, "publisher_stop_requested", Mock(return_value=False))
    monkeypatch.setattr(handover, "publish_path", Mock(side_effect=lambda *a, **k: order.append("arrived") or 12))
    release = Mock(side_effect=lambda *a, **k: order.append("release") or "Sent right gripper release")
    monkeypatch.setattr(handover, "send_gripper_signal", release)
    def thanks(*args, **kwargs):
        if "on_return_home" in kwargs:
            kwargs["on_return_home"]()
        return "thanks"

    monkeypatch.setattr(handover, "execute_thanks", Mock(side_effect=thanks))
    monkeypatch.setattr(handover, "publish_home", Mock(return_value="HOME"))
    monkeypatch.setattr(handover, "return_grasp_hand_home_slowly", Mock(return_value="HOME"))
    monkeypatch.setattr(handover, "execute_opening_wave_after_thanks", Mock(return_value="wave"))
    monkeypatch.setattr(handover.time, "sleep", Mock())
    fallback = Mock(return_value=SimpleNamespace(ok=True, status="fallback Place"))
    monkeypatch.setattr(handover, "execute_fixed_place_after_grasp", fallback)
    return order, release, fallback


def test_tactile_release_follows_arrival_and_targets_right_once(motion):
    order, release, fallback = motion
    tactile = Mock()
    tactile.arm.side_effect = lambda: order.append("arm")
    tactile.poll.side_effect = lambda: order.append("pull") or True
    prompt = Mock()
    requested = Event()
    ready = Event()
    result = handover.execute_handover_after_grasp(
        Mock(), "right", right_args(), grasp_confirmed=True,
        release_requested=requested, ready_event=ready,
        tactile=tactile, release_prompt=prompt,
    )
    assert result.ok
    assert order == ["arrived", "arm", "pull", "release"]
    release.assert_called_once_with("release", ANY, hand="right")
    prompt.assert_called_once_with()
    fallback.assert_not_called()
    assert requested.is_set() and not ready.is_set()
    assert "release_confirmed_by=tactile" in result.status


@pytest.mark.parametrize("action", ["fallback", "retry", "pause"])
def test_c_d_and_pause_during_poll_prevent_tactile_release(motion, monkeypatch, action):
    order, release, fallback = motion
    fallback_event, retry_event = Event(), Event()
    stopped = [False]
    monkeypatch.setattr(handover, "publisher_stop_requested", lambda p: stopped[0])

    def poll():
        if action == "fallback":
            fallback_event.set()
        elif action == "retry":
            retry_event.set()
        else:
            stopped[0] = True
        return True

    tactile = Mock()
    tactile.poll.side_effect = poll
    requested = Event()
    result = handover.execute_handover_after_grasp(
        Mock(), "right", right_args(), grasp_confirmed=True,
        release_requested=requested, ready_event=Event(),
        fallback_requested=fallback_event, new_round_requested=retry_event,
        tactile=tactile,
    )
    assert not requested.is_set()
    if action == "retry":
        # D opens only after returning HOME, not as a successful handover.
        assert result.ok and "NEW_ROUND" in result.status
        handover.return_grasp_hand_home_slowly.assert_called_once()
        release.assert_called_once_with("release", ANY, hand="right")
    else:
        release.assert_not_called()
        assert result.ok == (action == "fallback")
    assert fallback.called == (action == "fallback")


def test_b_cannot_release_during_right_tactile_handover():
    app = GraspDemoApp.__new__(GraspDemoApp)
    app.state = RuntimeState()
    app.place_handover_task = app.handover_tactile = True
    app.handover_ready = Event()
    app.handover_ready.set()
    app.handover_release_requested = Event()
    app.manual_home_future = None
    assert app.handle_key(ord("b"), None)
    assert not app.handover_release_requested.is_set()
    assert "B disabled" in app.state.status


def test_no_pull_timeout_uses_existing_fallback(motion, monkeypatch):
    order, release, fallback = motion
    monkeypatch.setattr(handover, "HANDOVER_CONFIRM_TIMEOUT_SEC", 0)
    tactile = Mock()
    result = handover.execute_handover_after_grasp(
        Mock(), "right", right_args(), grasp_confirmed=True,
        release_requested=Event(), ready_event=Event(), tactile=tactile,
    )
    assert result.ok and "timed out" in result.status
    release.assert_not_called()
    fallback.assert_called_once()
    tactile.poll.assert_not_called()


def test_service_closes_sensors_and_clears_ready_on_exception(monkeypatch):
    service = RobotActionService.__new__(RobotActionService)
    service.args = right_args()
    service.ik_publisher = Mock()
    monitor = Mock()
    monitor.__enter__ = Mock(return_value=monitor)
    monitor.__exit__ = Mock(return_value=False)
    factory = Mock(return_value=monitor)
    monkeypatch.setattr("grasp_core.execution.robot_skill_service.TactileHandover", factory)
    executor = Mock(side_effect=RuntimeError("motion failed"))
    monkeypatch.setattr("grasp_core.execution.robot_skill_service.execute_handover_after_grasp", executor)
    ready = Event()
    ready.set()
    with pytest.raises(RuntimeError, match="motion failed"):
        service.publish_handover(
            hand="right", grasp_confirmed=True,
            release_requested=Event(), ready_event=ready,
        )
    factory.assert_called_once_with(service.args, "right")
    assert executor.call_args.kwargs["tactile"] is monitor
    monitor.__exit__.assert_called_once()
    assert not ready.is_set()


def test_service_rejects_wrong_right_endpoint_before_motion(monkeypatch):
    service = RobotActionService.__new__(RobotActionService)
    service.args = right_args(right_gripper_server="192.168.10.11:55551")
    service.ik_publisher = Mock()
    executor = Mock()
    monkeypatch.setattr("grasp_core.execution.robot_skill_service.execute_handover_after_grasp", executor)
    with pytest.raises(ValueError, match="requires right gripper"):
        service.publish_handover(
            hand="right", grasp_confirmed=True,
            release_requested=Event(), ready_event=Event(),
        )
    executor.assert_not_called()
