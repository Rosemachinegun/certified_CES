from argparse import Namespace
from threading import Lock
from unittest.mock import Mock, MagicMock

import grpc
import pytest

from daimon_gripper import grip_signal_device  # Loads the local SDK.
from daimon_gripper.grip_signal_receiver import GripSignalReceiver
from dm_lingkong_grip_sdk.grpc_client import CanClient
from grasp_core.communication import gripper_signal
from grasp_core.execution.robot_skill_service import action_failed


@pytest.mark.parametrize("error", [grpc.RpcError("offline"), RuntimeError("send failed")])
def test_send_failure_releases_lock_and_sets_rpc_deadline(error):
    client = CanClient.__new__(CanClient)
    client.is_connected = True
    client.logger = Mock()
    client.stub = Mock()
    client.stub.SendCan.side_effect = error
    client._send_lock = Lock()
    client._send_data_num = 0

    assert client.send_can(1, [0] * 8) is False
    assert not client._send_lock.locked()
    assert client.stub.SendCan.call_args.kwargs["timeout"] == 2.0


@pytest.mark.parametrize("reply", [b"BUSY command already running", b""])
def test_rejected_or_empty_receiver_reply_is_failure(monkeypatch, reply):
    connection = MagicMock()
    connection.__enter__.return_value.recv.return_value = reply
    monkeypatch.setattr(gripper_signal.socket, "create_connection", Mock(return_value=connection))
    args = Namespace(grip_signal_host="127.0.0.1", grip_signal_port=55661,
                     grip_signal_timeout_sec=1.0)

    status = gripper_signal._send_single_gripper_signal("release", args, label="right")

    assert status.startswith("Gripper command failed")
    assert action_failed(status)


def test_disconnected_cached_gripper_is_replaced_before_next_command(monkeypatch):
    receiver = GripSignalReceiver(Namespace(token=None))
    old_grip = Mock()
    old_grip.client.is_connected = False
    receiver.feedback_grip = old_grip
    new_grip = Mock()
    init = Mock(return_value=new_grip)
    monkeypatch.setattr("daimon_gripper.grip_signal_receiver.init_gripper", init)

    assert receiver.ensure_feedback_grip() == (new_grip, "new")
    old_grip.close.assert_called_once_with(reset_torque=False)
    init.assert_called_once_with(receiver.args, command="check")


def test_lost_connection_during_release_is_not_reported_as_success():
    receiver = GripSignalReceiver(Namespace(token=None))
    grip = Mock()
    grip.client.is_connected = True
    receiver.feedback_grip = grip

    def disconnect(_grip):
        grip.client.is_connected = False
        return 0

    receiver.runner.release = disconnect
    assert receiver.run_cached_motion("release") == 1
    assert receiver.feedback_grip is None


def test_close_releases_channel_even_after_rpc_marked_it_disconnected():
    client = CanClient.__new__(CanClient)
    client.is_connected = False
    client.channel = Mock()
    client.logger = Mock()
    client.close()
    client.channel.close.assert_called_once_with()


def test_background_polling_stops_after_disconnect():
    grip = grip_signal_device.LingkongGrip.__new__(grip_signal_device.LingkongGrip)
    grip.client = Mock(is_connected=False)
    grip._request_running = True
    grip._send_read_pos_cmd = Mock()
    grip._send_request()
    assert not grip._request_running
    grip._send_read_pos_cmd.assert_not_called()
