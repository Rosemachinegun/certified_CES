from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from diamond_pack import DiamondPackApp, PullReleaseDetector, build_argparser, normalize_args


def args():
    return normalize_args(build_argparser().parse_args(['--pull-threshold', '0.25']))


def ready_detector():
    detector = PullReleaseDetector(args())
    detector.arm([1], 0.0)
    for i in range(8):
        t = 0.6 + i * 0.02
        detector.update({1: (i, t, np.zeros((10, 10, 2)))}, t)
    assert detector.state == "ARMED"
    return detector


def test_immediate_release_at_threshold_and_only_once():
    d = ready_detector()
    zero = np.zeros((10, 10, 2))
    assert d.args.pull_threshold == .25
    pull = zero.copy()
    pull[..., 0] = .249
    assert not d.update({1: (8, .8, pull)}, .8)
    pull[..., 0] = .25
    assert d.update({1: (9, .81, pull)}, .81)
    assert not d.update({1: (10, .82, pull)}, .82)


def test_repeated_stale_missing_and_invalid_frames_do_not_release():
    for bad in (None, (10, 1.5, np.full((10, 10, 2), np.nan))):
        d = ready_detector()
        pull = np.ones((10, 10, 2))
        assert not d.update({1: (9, .8, np.zeros_like(pull))}, .8)
        assert not d.update({1: (9, .8, pull)}, 1.0)
        assert not d.update({1: (9, .8, pull)}, 1.4)
        assert not d.update({1: bad}, 1.5)
        assert d.update({1: (11, 1.6, pull)}, 1.6)


def test_other_sensor_and_small_local_noise_do_not_release():
    d = ready_detector()
    noise = np.zeros((10, 10, 2))
    noise[0, 0] = 100
    for i in range(10):
        t = .8 + i * .05
        assert not d.update({1: (10 + i, t, noise), 3: (i, t, np.ones_like(noise))}, t)


def test_grip_success_selects_correct_sensors_and_release_is_once():
    app = DiamondPackApp.__new__(DiamondPackApp)
    app.args = args()
    app.pull_detector = PullReleaseDetector(app.args)
    app.tactile_workers = [SimpleNamespace(spec=SimpleNamespace(sensor_id=i, remote_addr=host))
                           for i, host in [(1, '192.168.10.11:50051'), (3, '192.168.14.10:50051')]]
    app.gripper_command = 'grip'
    app.gripper_future = Future()
    app.gripper_future.set_result('Sent left gripper grip: OK grip done exit_code=0')
    app._collect_gripper_result()
    assert list(app.pull_detector.sensors) == [1]
    app.pull_detector = ready_detector()
    events = []
    app.send_gripper = events.append
    from unittest.mock import patch
    for i, t in enumerate([.8, .9, 1.0, 1.1]):
        app.pull_workers = [SimpleNamespace(spec=SimpleNamespace(sensor_id=1),
                            latest_pull_snapshot=lambda i=i, t=t: (10+i, t, np.ones((10, 10, 2))))]
        with patch('diamond_pack.time.monotonic', return_value=t):
            app._check_pull_release()
    assert events == ['release']


def test_failed_grip_does_not_arm():
    app = DiamondPackApp.__new__(DiamondPackApp)
    app.args = args()
    app.pull_detector = PullReleaseDetector(app.args)
    app.gripper_command = 'grip'
    app.gripper_future = Future()
    app.gripper_future.set_result('OK GRASP_FAILED_MIN_LIMIT grip done exit_code=2')
    app._collect_gripper_result()
    assert app.pull_detector.state == 'IDLE'


def test_control_releases_without_ui_rendering_or_logging():
    import threading
    import time
    from unittest.mock import patch

    app = DiamondPackApp(args())
    app.pull_detector = ready_detector()
    released = threading.Event()
    calls = []
    def send(command, config, hand):
        calls.append((command, hand))
        released.set()
        return 'Sent left gripper release: OK release done exit_code=0'
    app.pull_workers = [SimpleNamespace(
        spec=SimpleNamespace(sensor_id=1),
        latest_pull_snapshot=lambda: (99, time.monotonic(), np.ones((10, 10, 2))),
    )]
    with patch('diamond_pack.send_gripper_signal', side_effect=send):
        app.control_thread = threading.Thread(target=app._control_loop)
        app.control_thread.start()
        try:
            # No UI ticks or print calls are needed to send the command.
            assert released.wait(1.0)
        finally:
            app.control_stop.set()
            app.control_thread.join(timeout=1)
            app.command_executor.shutdown(wait=True)
    assert calls == [('release', 'left')]
