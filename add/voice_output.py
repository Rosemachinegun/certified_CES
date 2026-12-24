"""Asynchronous voice prompt playback for the grasping demo.

The player deliberately runs outside the camera/UI loop.  Call ``poll`` from
that loop to learn when the complete prompt sequence has finished; microphone
recording can then start without capturing Marvin's own voice.
"""

from __future__ import annotations
import random
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Sequence

from add.new_round import NEW_ROUND_SEQUENCE, START_NEW_ROUND


DEFAULT_VOICE_DIR = Path.home() / "marvin_voice"
WELCOME_SEQUENCE = ("01_greeting", "02_1_first_gift_question")
REPEAT_QUESTION_SEQUENCE = ("02_2_repeat_question",)
TASK_FAILED_SEQUENCE = ("03_1_task_failed",)
TASK_ACCEPTED_SEQUENCE = ("03_2_task_accepted",)
GRASP_FAILED_SEQUENCE = ("04_1_grasp_failed",)
REGRASP_OOPSY_SEQUENCE = ("06_3_oopsy",)
RECOMMENDED_GIFT_FILE = Path(
    "03_2_task_accepted/04_let_me_pick_a_gift_for_you.mp3"
)
REPLY_THANKS_SEQUENCE = ("05_1_reply_thanks",)
B_GOODBYE_THANKS_FILE = Path(
    "05_1_reply_thanks/05_thank_you_for_your_time.mp3"
)
NO_HANDOVER_SEQUENCE = ("05_2_no_handover",)
GOODBYE_SEQUENCE = ("06_1_goodbye",)
DECLINED_GIFT_FILES = (
    Path("05_2_no_handover/02_none_for_you_then.mp3"),
    Path("06_1_goodbye/02_hope_to_see_you_again.mp3"),
)
START_RECOGNITION = "start_recognition"
START_RETRY_RECOGNITION = "start_retry_recognition"
START_RECOMMENDED_GIFT = "start_recommended_gift"
PROMPT_ONLY = "prompt_only"


@dataclass(frozen=True)
class _PlaybackRequest:
    files: tuple[Path, ...]
    purpose: str
    generation: int
    done: Event = field(default_factory=Event, compare=False)
    started: Event = field(default_factory=Event, compare=False)


@dataclass(frozen=True)
class VoicePlaybackResult:
    """Result produced after every file in a prompt sequence is played."""

    files: tuple[Path, ...]
    purpose: str = PROMPT_ONLY
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class VoiceOutput:
    """Select and play one MP3 from each requested prompt directory."""

    def __init__(
        self,
        voice_dir: str | Path = DEFAULT_VOICE_DIR,
        *,
        player: str | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.voice_dir = Path(voice_dir).expanduser()
        self.player = player or self._find_player()
        self._rng = rng or random.Random()
        self._requests: Queue[_PlaybackRequest | None] = Queue()
        self._results: Queue[VoicePlaybackResult] = Queue()
        self._active = Event()
        self._closed = Event()
        self._generation = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._state_lock = Lock()
        self._thread = Thread(
            target=self._playback_worker,
            name="voice-output",
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _find_player() -> str:
        for name in ("ffplay", "mpg123", "cvlc"):
            executable = shutil.which(name)
            if executable:
                return executable
        raise RuntimeError("No MP3 player found (tried ffplay, mpg123, and cvlc)")

    @property
    def running(self) -> bool:
        return self._active.is_set() or not self._requests.empty()

    def _select_files(self, directories: Sequence[str]) -> tuple[Path, ...]:
        selected: list[Path] = []
        for directory_name in directories:
            directory = self.voice_dir / directory_name
            candidates = sorted(directory.glob("*.mp3"))
            if not candidates:
                raise FileNotFoundError(f"No MP3 files found in {directory}")
            selected.append(self._rng.choice(candidates))
        return tuple(selected)

    def play_welcome(self) -> str:
        """Play greeting -> first gift question without blocking the UI."""
        return self.play_sequence(WELCOME_SEQUENCE, purpose=START_RECOGNITION)

    def play_task_accepted(self) -> str:
        """Acknowledge a valid recognized gift request."""
        return self.play_sequence(TASK_ACCEPTED_SEQUENCE)

    def play_repeat_question(self) -> str:
        """Ask for the gift again before a shorter second recording."""
        return self.play_sequence(
            REPEAT_QUESTION_SEQUENCE,
            purpose=START_RETRY_RECOGNITION,
        )

    def play_recommended_gift(self) -> str:
        """Play the fixed E-key recommendation prompt before auto-picking."""
        path = self.voice_dir / RECOMMENDED_GIFT_FILE
        if not path.is_file():
            return f"Voice prompt unavailable: file not found: {path}"
        status, _request = self._queue_files((path,), START_RECOMMENDED_GIFT)
        return status

    def play_new_round(self) -> str:
        """Play the D-key retry prompt before starting fresh perception."""
        return self.play_sequence(NEW_ROUND_SEQUENCE, purpose=START_NEW_ROUND)

    def play_task_failed(self) -> str:
        """Tell the user that speech or the requested gift was not found."""
        return self.play_sequence(TASK_FAILED_SEQUENCE)

    def play_grasp_failed(self) -> str:
        """Tell the user that grasp retries have been exhausted."""
        return self.play_sequence(GRASP_FAILED_SEQUENCE)

    def play_regrasp_oopsy(self) -> str:
        """Acknowledge a failed grasp before starting another attempt."""
        return self.play_sequence(REGRASP_OOPSY_SEQUENCE)

    def play_reply_thanks(self) -> str:
        """Reply to the recipient while the confirmed handover completes."""
        return self.play_sequence(REPLY_THANKS_SEQUENCE)

    def play_goodbye(self) -> str:
        """Wait for goodbye playback to start, then overlap the final wave."""
        status, request = self._queue_sequence(GOODBYE_SEQUENCE, PROMPT_ONLY)
        if request is not None:
            while not request.started.wait(timeout=0.05):
                if request.done.is_set():
                    break
        return status

    def play_b_goodbye(self, *, declined: bool = False) -> str:
        """Queue refusal then goodbye, or B's thank-you then goodbye."""
        if declined:
            files = tuple(self.voice_dir / name for name in DECLINED_GIFT_FILES)
            for path in files:
                if not path.is_file():
                    return f"Voice prompt unavailable: file not found: {path}"
            status, _request = self._queue_files(files, PROMPT_ONLY)
            return status
        thanks_path = self.voice_dir / B_GOODBYE_THANKS_FILE
        if not thanks_path.is_file():
            return f"Voice prompt unavailable: file not found: {thanks_path}"
        try:
            goodbye_files = self._select_files(GOODBYE_SEQUENCE)
        except (OSError, RuntimeError) as exc:
            return f"Voice prompt unavailable: {exc}"
        status, _request = self._queue_files(
            (thanks_path, *goodbye_files), PROMPT_ONLY
        )
        return status

    def play_no_handover_then_goodbye(self) -> str:
        """Queue no-handover and goodbye while fallback Place proceeds."""
        return self.play_sequence(
            (*NO_HANDOVER_SEQUENCE, *GOODBYE_SEQUENCE), purpose=PROMPT_ONLY
        )

    def play_sequence(
        self,
        directories: Sequence[str],
        *,
        purpose: str = PROMPT_ONLY,
    ) -> str:
        """Queue one prompt sequence and return a user-facing status."""
        status, _request = self._queue_sequence(directories, purpose)
        return status

    def _queue_sequence(
        self,
        directories: Sequence[str],
        purpose: str,
    ) -> tuple[str, _PlaybackRequest | None]:
        if self._closed.is_set():
            return "Voice prompt unavailable: player is closed", None
        try:
            files = self._select_files(directories)
        except (OSError, RuntimeError) as exc:
            return f"Voice prompt unavailable: {exc}", None

        return self._queue_files(files, purpose)

    def _queue_files(
        self,
        files: tuple[Path, ...],
        purpose: str,
    ) -> tuple[str, _PlaybackRequest | None]:
        """Queue already-resolved prompt files."""
        if self._closed.is_set():
            return "Voice prompt unavailable: player is closed", None

        was_running = self.running
        with self._state_lock:
            generation = self._generation
        request = _PlaybackRequest(
            files=files,
            purpose=purpose,
            generation=generation,
        )
        self._requests.put(request)
        names = " -> ".join(path.parent.name for path in files)
        action = "queued" if was_running else "playing"
        return f"Voice prompt {action}: {names}", request

    def _command(self, path: Path) -> list[str]:
        name = Path(self.player).name
        if name == "ffplay":
            return [self.player, "-nodisp", "-autoexit", "-loglevel", "error", str(path)]
        if name == "cvlc":
            return [self.player, "--play-and-exit", "--intf", "dummy", str(path)]
        return [self.player, "-q", str(path)]

    def _is_current(self, generation: int) -> bool:
        with self._state_lock:
            return generation == self._generation and not self._closed.is_set()

    def _playback_worker(self) -> None:
        while True:
            request = self._requests.get()
            if request is None:
                return
            if not self._is_current(request.generation):
                request.done.set()
                continue
            self._active.set()
            self._play_files(request)
            self._active.clear()

    def _play_files(self, request: _PlaybackRequest) -> None:
        error: str | None = None
        try:
            for path in request.files:
                if not self._is_current(request.generation):
                    return
                print(f"[voice-output] playing {path}", flush=True)
                process = subprocess.Popen(self._command(path))
                with self._state_lock:
                    self._process = process
                    cancelled = request.generation != self._generation
                if cancelled:
                    process.terminate()
                else:
                    request.started.set()
                return_code = process.wait()
                with self._state_lock:
                    self._process = None
                if not self._is_current(request.generation):
                    return
                if return_code != 0:
                    raise RuntimeError(
                        f"player exited with status {return_code}: {path.name}"
                    )
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            print(f"[voice-output] playback failed: {error}", flush=True)
        finally:
            with self._state_lock:
                self._process = None
            request.done.set()

        if self._is_current(request.generation):
            self._results.put(
                VoicePlaybackResult(
                    files=request.files,
                    purpose=request.purpose,
                    error=error,
                )
            )

    def poll(self) -> VoicePlaybackResult | None:
        """Return one completed sequence result without blocking."""
        try:
            return self._results.get_nowait()
        except Empty:
            return None

    def cancel(self) -> None:
        """Stop playback and discard any unconsumed completion."""
        with self._state_lock:
            self._generation += 1
            process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
        while True:
            try:
                request = self._requests.get_nowait()
            except Empty:
                break
            if request is not None:
                request.done.set()
        while True:
            try:
                self._results.get_nowait()
            except Empty:
                break

    def close(self) -> None:
        if self._closed.is_set():
            return
        self.cancel()
        self._closed.set()
        self._requests.put(None)
        self._thread.join(timeout=2.0)
