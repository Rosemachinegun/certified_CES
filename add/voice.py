#!/usr/bin/env python3
"""Voice-command boundary for the grasp demo.

This module owns the V-key recording lifecycle, STT worker thread, thread-safe
queue, bilingual target parsing, active one-shot target, and dynamic SAM3 prompt
selection. It never calls perception, IK, the robot, or the gripper.

The optional microphone/STT dependencies are imported lazily so the rest of
the application can still start with voice disabled or unconfigured.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Callable, Protocol

from add.settings import VOICE_ENABLED


VOICE_RECORD_SECONDS = 5.0
VOICE_POLL_SECONDS = 0.5
VOICE_SAMPLE_RATE = 16_000
VOICE_MIN_RMS = float(os.getenv("VOICE_MIN_RMS", "0.001"))
VOICE_GAIN = float(os.getenv("VOICE_GAIN", "1.0"))
VOICE_AUTO_GAIN = float(os.getenv("VOICE_AUTO_GAIN", "8.0"))
VOICE_LANGUAGE = os.getenv("VOICE_LANGUAGE", "en")
VOICE_HOTWORDS = {
    "en": (
        "Marvin give me pick up grab take bring hand me white toy toy doll like "
        "figurine plush toy stuffed toy teddy bear pencil case pencil box "
        "stationery box container storage box black case black container black box"
    ),
    "zh": (
        "Marvin 机械臂 抓取 夹取 我想要 递给我 给我推荐一个 推荐 "
        "玩具 白色玩具 白玩具 玩偶 娃娃 公仔 毛绒玩具 笔盒 文具盒 "
        "铅笔盒 盒子 收纳盒 容器 黑盒 黑色盒子 黑色收纳盒 黑色容器"
    ),
}

WHITE_TOY_KEYWORDS = (
    # Keep generic toy names because there is only one graspable toy class.
    "白色玩具", "白玩具", "毛绒玩具", "玩偶", "娃娃", "公仔", "玩具",
    "whitetoy", "stuffedtoy", "plushtoy", "teddybear", "figurine", "doll", "toy","door","front","plush toy"
)
BLACK_BOX_KEYWORDS = (
    # Keep generic box names because there is only one graspable box class.
    "黑色收纳盒", "黑色容器", "黑色盒子", "黑盒", "文具盒", "铅笔盒", "笔盒", "收纳盒", "盒子", "容器",
    "blackcontainer", "blackcase", "blackbox", "stationerybox", "pencilcase",
    "pencilbox", "storagebox", "container", "case", "box", "pen","pencase"
)
NEGATIVE_KEYWORDS = ("不要", "别", "取消", "停止", "不需要", "不用", "no", "don't", "dont", "cancel", "stop", "never mind")


def has_negative_intent(text: str) -> bool:
    command = re.sub(r"[\s，。！？、,!.?]", "", text).lower()
    return any(word.replace(" ", "") in command for word in NEGATIVE_KEYWORDS)


def has_voice_target_keyword(text: str) -> bool:
    command = re.sub(r"[\s，。！？、,!.?]", "", text).lower()
    return any(name.replace(" ", "") in command for name in (*WHITE_TOY_KEYWORDS, *BLACK_BOX_KEYWORDS))


def normalize_voice_language(language: str) -> str:
    """Return the Whisper language code accepted by this command parser."""
    normalized = str(language).strip().lower().replace("_", "-")
    aliases = {
        "en": "en",
        "eng": "en",
        "english": "en",
        "en-us": "en",
        "en-gb": "en",
        "zh": "zh",
        "zho": "zh",
        "chi": "zh",
        "chinese": "zh",
        "zh-cn": "zh",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported voice language: {language!r}") from exc


def voice_hotwords(language: str) -> str:
    """Return language-specific vocabulary hints for Faster-Whisper."""
    return VOICE_HOTWORDS[normalize_voice_language(language)]


def voice_language_from_chinese(is_chinese: bool) -> str:
    """Return ``zh`` for Chinese input and ``en`` for English input.

    ``is_chinese`` must be a real boolean: ``True`` selects Chinese and
    ``False`` selects English.  Rejecting strings avoids the common Python
    pitfall where ``bool("false")`` is still ``True``.
    """
    if not isinstance(is_chinese, bool):
        raise TypeError("is_chinese must be True or False")
    return "zh" if is_chinese else "en"


class SpeechResult(Protocol):
    text: str


class SpeechRecognizer(Protocol):
    def listen_once(self, duration: float | None = None) -> SpeechResult: ...


@dataclass(frozen=True, slots=True)
class _TextResult:
    text: str


class VoiceToText:
    """Record from the default microphone and transcribe with Faster-Whisper.

    All optional imports are delayed until the user presses ``V``.  The model
    can be a Hugging Face model name or a local CTranslate2 model directory.
    Environment variables are intentionally simple so this module also works
    when launched outside the full application:

    ``FASTER_WHISPER_MODEL`` (default: bundled snapshot, then ``small``)
    ``FASTER_WHISPER_DEVICE`` (``cuda`` or ``cpu``; default: auto)
    ``FASTER_WHISPER_COMPUTE_TYPE`` (default: auto)
    ``VOICE_INPUT_DEVICE`` (optional sounddevice input-device index/name)
    ``VOICE_LANGUAGE`` (``en`` or ``zh``; default: ``zh``)
    """

    def __init__(self, language: str = VOICE_LANGUAGE) -> None:
        cache = (Path(__file__).resolve().parents[1] / "perception" / "models"
                 / "models--Systran--faster-whisper-small")
        ref = cache / "refs" / "main"
        default_model = "small"
        if ref.is_file():
            snapshot = cache / "snapshots" / ref.read_text().strip()
            if all((snapshot / name).is_file() for name in
                   ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")):
                default_model = str(snapshot)
        self.model_name = os.getenv("FASTER_WHISPER_MODEL", default_model)
        self.device = os.getenv("FASTER_WHISPER_DEVICE", "auto")
        self.compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "auto")
        self.input_device = os.getenv("VOICE_INPUT_DEVICE")
        self.language = normalize_voice_language(language)
        self._model = None

    def switch_language(self, language: str) -> str:
        """Switch recognition language without reloading the multilingual model."""
        self.language = normalize_voice_language(language)
        print(f"[voice] recognition language={self.language}", flush=True)
        return self.language

    def set_chinese_input(self, is_chinese: bool) -> str:
        """Use Chinese input when true, otherwise use English input."""
        return self.switch_language(voice_language_from_chinese(is_chinese))

    def _load_model(self):
        from faster_whisper import WhisperModel

        device = self.device
        compute_type = self.compute_type
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        print(
            f"[voice] loading Faster-Whisper model={self.model_name} "
            f"device={device} compute_type={compute_type}",
            flush=True,
        )
        self._model = WhisperModel(
            self.model_name,
            device=device,
            compute_type=compute_type,
        )
        return self._model

    def listen_once(self, duration: float | None = None) -> SpeechResult:
        # Use the host ALSA configuration so Conda can reach PulseAudio.
        if Path("/usr/share/alsa/alsa.conf").is_file():
            os.environ.setdefault("ALSA_CONFIG_PATH", "/usr/share/alsa/alsa.conf")
        if Path("/usr/lib/x86_64-linux-gnu/alsa-lib").is_dir():
            os.environ.setdefault("ALSA_PLUGIN_DIR", "/usr/lib/x86_64-linux-gnu/alsa-lib")
        import sounddevice as sd
        import numpy as np

        seconds = float(VOICE_RECORD_SECONDS if duration is None else duration)
        device = self.input_device
        if device is not None and device.isdigit():
            device = int(device)
        if device is None:
            device = sd.default.device[0]
        device_info = sd.query_devices(device, "input")
        native_rate = int(round(float(device_info["default_samplerate"])))
        max_channels = int(device_info["max_input_channels"])
        if max_channels < 1:
            raise RuntimeError(f"Audio device has no input channels: {device_info['name']}")
        print(f"[voice] input={device_info['name']} rate={native_rate} Hz; recording for {seconds:g} seconds...", flush=True)
        # Accumulate short chunks and transcribe after each one. A recognized
        # object or negation ends the remaining recording window immediately.
        model = self._model or self._load_model()
        chunks = []
        audio = np.empty(0, dtype=np.float32)
        best_partial = ""
        consecutive_decisions = 0
        chunk_frames = max(1, int(VOICE_POLL_SECONDS * native_rate))
        total_frames = int(seconds * native_rate)
        for offset in range(0, total_frames, chunk_frames):
            count = min(chunk_frames, total_frames - offset)
            chunk = sd.rec(count, samplerate=native_rate, channels=1,
                           dtype="float32", device=device, blocking=True)
            chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
            native_audio = np.concatenate(chunks)
            source_x = np.linspace(0.0, 1.0, len(native_audio), endpoint=False)
            target_length = int(round(len(native_audio) * VOICE_SAMPLE_RATE / native_rate))
            target_x = np.linspace(0.0, 1.0, target_length, endpoint=False)
            audio = (native_audio if native_rate == VOICE_SAMPLE_RATE else
                     np.interp(target_x, source_x, native_audio).astype(np.float32))
            segments, _info = model.transcribe(
                audio, language=self.language, beam_size=5,
                condition_on_previous_text=False, vad_filter=False,
                hotwords=voice_hotwords(self.language),
            )
            partial = "".join(segment.text for segment in segments).strip()
            # Keep interim text private to this worker. Only the completed
            # utterance is queued, so the UI cannot announce a temporary
            # "not understood" result while the five-second window is open.
            if partial:
                best_partial = partial
            chunk_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
            # Do not let Whisper's short-noise hallucinations (for example,
            # "black box" from near silence) cut off the recording window.
            # Positive early decisions must pass the normal command parser;
            # negatives retain priority over any object in the phrase.
            if chunk_rms >= VOICE_MIN_RMS and (
                has_negative_intent(partial) or parse_voice_target(partial) is not None
            ):
                consecutive_decisions += 1
            else:
                consecutive_decisions = 0
            # A single 0.5-second Whisper hypothesis is often a hallucination
            # from noise. Require two consecutive positive hypotheses before
            # cutting off the recording window.
            if consecutive_decisions >= 2:
                print(f"[voice] early decision after {len(native_audio) / native_rate:.1f}s", flush=True)
                break
        if VOICE_GAIN != 1.0:
            audio = np.clip(audio * VOICE_GAIN, -1.0, 1.0)
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
        if rms < VOICE_MIN_RMS:
            print(
                f"[voice] no speech detected (RMS={rms:.6f}, "
                f"peak={float(np.max(np.abs(audio))) if audio.size else 0.0:.6f})",
                flush=True,
            )
            return _TextResult("")
        # USB microphones can expose a very small float amplitude.  Boost
        # quiet recordings before Whisper while keeping a hard gain limit.
        if 0.0 < VOICE_AUTO_GAIN and rms < 0.02:
            auto_gain = min(VOICE_AUTO_GAIN, 0.02 / rms)
            audio = np.clip(audio * auto_gain, -1.0, 1.0)
            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        print(
            f"[voice] audio level RMS={rms:.6f} "
            f"peak={float(np.max(np.abs(audio))):.6f}",
            flush=True,
        )
        model = self._model or self._load_model()
        segments, _info = model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=True,
            hotwords=voice_hotwords(self.language),
        )
        text = "".join(segment.text for segment in segments).strip()
        if not text:
            # Some microphones produce speech below the Silero VAD threshold.
            # Retry once without VAD; this is still bounded to one recording.
            segments, _info = model.transcribe(
                audio,
                language=self.language,
                beam_size=5,
                condition_on_previous_text=False,
                vad_filter=False,
                hotwords=voice_hotwords(self.language),
            )
            text = "".join(segment.text for segment in segments).strip()
        if not text and rms >= VOICE_MIN_RMS:
            text = best_partial
        print(f"[voice] recognized: {text or '<no speech>'}", flush=True)
        return _TextResult(text)


@dataclass(frozen=True, slots=True)
class ParsedVoiceCommand:
    """One STT result parsed on the application main thread."""

    text: str
    target: str | None
    status: str
    handover: bool = False
    negative: bool = False


def requests_handover(text: str) -> bool:
    """Return whether a transcript explicitly asks for a handover."""
    command = re.sub(r"[\s，。！？、,!.?]", "", text).lower()
    return any(
        phrase in command
        for phrase in (
            "我想要", "递给我", "递给", "交给我", "交给", "拿给我",
            "给我拿", "给我一个", "给我推荐", "推荐给我", "给我",
        )
    ) or any(
        phrase in command for phrase in ("giveme", "handme", "bringme", "wanta","likea","maybe","recommend")
    )


def requests_recommendation(text: str) -> bool:
    """Return whether an English transcript asks for a recommendation."""
    return (
        re.search(
            r"\b(?:recommend|suggest|recommendation|surprise)\b",
            text,
            flags=re.IGNORECASE,
        )
        is not None
        or any(word in text for word in ("推荐", "推荐一个", "推荐给我"))
    )


def parse_voice_target(text: str) -> str | None:
    """Map an object keyword or grasp instruction to an object label."""
    command = re.sub(r"[\s，。！？、,!.?]", "", text).lower()
    recommendation = "给我推荐一个" in command
    if not command or has_negative_intent(command):
        return None

    # A recommendation is deliberately deterministic: use the same toy
    # prompt and downstream handover policy as “把玩具递给我”.
    if recommendation:
        return "white toy"

    if any(name in command for name in BLACK_BOX_KEYWORDS):
        return "black box"
    if any(name in command for name in WHITE_TOY_KEYWORDS):
        return "white toy"
    return None


def sam_prompt_for_target(
    target: str | None,
    default_prompts: str,
    pick_templates: dict[str, object] | None,
) -> str:
    """Return prompts whose resulting labels can reuse existing YAML policies."""
    if target is None:
        return default_prompts
    return target


class VoiceGraspInput:
    """Manage one-shot speech recognition without controlling the robot."""

    def __init__(
        self,
        *,
        enabled: bool = VOICE_ENABLED,
        record_seconds: float = VOICE_RECORD_SECONDS,
        language: str = VOICE_LANGUAGE,
        recognizer_factory: Callable[[], SpeechRecognizer] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.record_seconds = float(record_seconds)
        self.language = normalize_voice_language(language)
        self._recognizer_factory = recognizer_factory
        self._recognizer: SpeechRecognizer | None = None
        self._queue: Queue[str] = Queue(maxsize=1)
        self._stop = Event()
        self._cancelled = Event()
        self._thread: Thread | None = None
        self.active_target: str | None = None
        self.active_handover = False

    @property
    def recognition_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def task_active(self) -> bool:
        return self.active_target is not None

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def request(
        self,
        *,
        robot_busy: bool,
        record_seconds: float | None = None,
    ) -> str | None:
        """Start one background recording; return the UI status to display."""
        if not self.enabled:
            return None
        if robot_busy or self.task_active:
            return "Voice command ignored: robot busy"
        if self.recognition_running or not self._queue.empty():
            return "Voice recognition already running"

        duration = (
            self.record_seconds
            if record_seconds is None
            else max(0.1, float(record_seconds))
        )
        self._cancelled.clear()
        self._thread = Thread(
            target=self._recognize_once,
            args=(duration,),
            name="voice-stt",
            daemon=True,
        )
        self._thread.start()
        return f"Voice recognition starting ({duration:g} s recording)"

    def _build_recognizer(self) -> SpeechRecognizer:
        if self._recognizer_factory is not None:
            return self._recognizer_factory()
        return VoiceToText(language=self.language)

    def switch_language(self, language: str) -> str:
        """Switch future STT calls between English and Chinese."""
        self.language = normalize_voice_language(language)
        if self._recognizer is not None:
            switch = getattr(self._recognizer, "switch_language", None)
            if callable(switch):
                switch(self.language)
        return self.language

    def set_chinese_input(self, is_chinese: bool) -> str:
        """Use Chinese input when true, otherwise use English input."""
        return self.switch_language(voice_language_from_chinese(is_chinese))

    def _recognize_once(self, duration: float | None = None) -> None:
        """Run only microphone/STT work and enqueue its text result."""
        duration = self.record_seconds if duration is None else float(duration)
        try:
            if self._recognizer is None:
                self._recognizer = self._build_recognizer()
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] STT unavailable: {exc}", flush=True)
            if not self._stop.is_set() and not self._cancelled.is_set():
                self.submit_transcript("")
            return

        if self._stop.is_set() or self._cancelled.is_set():
            return
        try:
            result = self._recognizer.listen_once(duration=duration)
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] recognition failed: {exc}", flush=True)
            if not self._stop.is_set() and not self._cancelled.is_set():
                self.submit_transcript("")
            return
        if self._stop.is_set() or self._cancelled.is_set():
            return
        self.submit_transcript(str(result.text))

    def submit_transcript(self, text: str) -> bool:
        """Queue STT text without exposing queue internals; useful for adapters/tests."""
        try:
            self._queue.put_nowait(str(text))
        except Full:
            print(f"[voice] command discarded (queue full): {text}", flush=True)
            return False
        return True

    def poll(self) -> ParsedVoiceCommand | None:
        """Parse at most one queued STT result on the caller's main thread."""
        try:
            text = self._queue.get_nowait()
        except Empty:
            return None

        text = text.strip()
        if not text:
            return ParsedVoiceCommand(text="", target=None, status="Voice: no speech detected")
        if has_negative_intent(text):
            return ParsedVoiceCommand(text=text, target=None, status="Voice: negative command; goodbye", negative=True)
        target = parse_voice_target(text)
        handover = requests_handover(text)
        if target is None:
            return ParsedVoiceCommand(
                text=text,
                target=None,
                status=f"Voice target not recognized: {text}",
            )
        return ParsedVoiceCommand(
            text=text,
            target=target,
            status=(
                f"Voice target recognized: {target} (handover)"
                if handover
                else f"Voice target recognized: {target}"
            ),
            handover=handover,
        )

    def activate(self, target: str, *, handover: bool = False) -> None:
        self.active_target = str(target)
        self.active_handover = bool(handover)

    def finish_task(self) -> None:
        self.active_target = None
        self.active_handover = False

    def sam_prompt(
        self,
        default_prompts: str,
        pick_templates: dict[str, object] | None,
    ) -> str:
        return sam_prompt_for_target(
            self.active_target,
            default_prompts,
            pick_templates,
        )

    def cancel(self) -> None:
        """Discard a recording result and clear the active one-shot target."""
        self._cancelled.set()
        self.finish_task()
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def close(self) -> None:
        self._stop.set()
        self.cancel()
        if self._thread is not None:
            self._thread.join(timeout=self.record_seconds + 1.0)
            self._thread = None


def main() -> int:
    """Small standalone STT/parser smoke test using the same voice flow."""
    voice = VoiceGraspInput(enabled=True)
    print("Press ENTER to record a voice grasp command, or Q to quit.")
    try:
        while input("> ").strip().lower() != "q":
            print(voice.request(robot_busy=False))
            if voice._thread is not None:
                voice._thread.join()
            parsed = voice.poll()
            print(parsed.status if parsed is not None else "No voice result")
    finally:
        voice.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
