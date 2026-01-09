import asyncio
import asyncio.subprocess as aio_subprocess
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

# --- PIPELINE CORE ---
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask

# --- SERVICES ---
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.services.tts_service import TTSService

# --- PROCESSORS ---
from pipecat.processors.aggregators.llm_response import (
    LLMAssistantAggregatorParams,
    LLMAssistantContextAggregator,
)
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.logger import FrameLogger
from pipecat.processors.text_transformer import StatelessTextTransformer

# --- TRANSPORT & VAD ---
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

# --- FRAMES ---
from pipecat.frames.frames import ErrorFrame, TextFrame, TTSStartedFrame, TTSStoppedFrame


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VoiceLoopConfig:
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    ollama_model: str = "qwen3:1.7b"
    ollama_url: str = "http://localhost:11434/v1"

    piper_binary_path: Path = Path("piper") / "piper.exe"
    piper_model_path: Path = Path("piper") / "en_GB-alan-low.onnx"
    piper_model_config_path: Optional[Path] = Path("piper") / "en_GB-alan-low.onnx.json"
    audio_out_sample_rate: int = 22_050
    audio_in_sample_rate: int = 16_000
    persona_prompt: str = (
        "You are Vega, a calm, confident personal assistant. "
        "Answer clearly in short, well-separated sentences with natural pauses like 'first', 'next', or 'finally'. "
        "Stay concise, give actionable suggestions, and remember personal preferences when they appear."
    )


# ---------------------------------------------------------------------------
# Helper processors
# ---------------------------------------------------------------------------

class AssistantPassThroughAggregator(LLMAssistantContextAggregator):
    """
    Default assistant aggregators keep the conversation history but swallow the
    streaming text frames. This subclass lets Piper receive the exact stream
    while still updating the context.
    """

    async def _handle_text(self, frame: TextFrame):
        await super()._handle_text(frame)
        await self.push_frame(frame)


EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"  # alchemical
    "\U0001F780-\U0001F7FF"  # geometric extended
    "\U0001F800-\U0001F8FF"  # arrows supplement
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA70-\U0001FAFF"  # symbols extended-A
    "\U00002700-\U000027BF"  # dingbats
    "\U000024C2-\U0001F251"  # enclosed characters
    "]"
)


SYMBOL_TRANSLATION = str.maketrans({c: " " for c in "*_`#"})
PAUSE_CHARS = set(" .,!?;:-\n\t")


def clean_tts_text(text: str) -> str:
    cleaned = text.translate(SYMBOL_TRANSLATION)
    cleaned = re.sub(r":[\w\-]+:", " ", cleaned)
    cleaned = EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def make_streaming_tts_cleaner() -> Callable[[str], str]:
    """
    Ensures each streamed chunk keeps natural word breaks so Piper pauses correctly.
    """

    last_char = "\n"

    def _transform(chunk: str) -> str:
        nonlocal last_char
        cleaned = clean_tts_text(chunk)
        if not cleaned:
            return ""

        needs_space = (
            last_char
            and last_char not in PAUSE_CHARS
            and cleaned[0].isalnum()
        )
        if needs_space:
            cleaned = f" {cleaned}"

        last_char = cleaned[-1]
        return cleaned

    return _transform


class LocalPiperCLITTSService(TTSService):
    """
    Runs the Piper CLI directly so we can use a local model stored in the repo.
    """

    def __init__(
        self,
        *,
        binary_path: Path,
        model_path: Path,
        model_config_path: Optional[Path] = None,
        extra_args: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._binary_path = Path(binary_path)
        self._model_path = Path(model_path)
        self._model_config_path = Path(model_config_path) if model_config_path else None
        self._extra_args = extra_args or []

    async def run_tts(self, text: str):
        logger.debug(f"{self}: Generating TTS [{text}]")
        if not self._binary_path.exists():
            error = f"Piper binary not found at {self._binary_path}"
            logger.error(error)
            yield ErrorFrame(error=error)
            return

        if not self._model_path.exists():
            error = f"Piper model not found at {self._model_path}"
            logger.error(error)
            yield ErrorFrame(error=error)
            return

        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        output_path = Path(tmp_path)

        cmd = [
            str(self._binary_path),
            "--model",
            str(self._model_path),
            "--output_file",
            str(output_path),
        ]
        if self._model_config_path and self._model_config_path.exists():
            cmd += ["--config", str(self._model_config_path)]
        cmd += self._extra_args

        try:
            await self.start_ttfb_metrics()
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=aio_subprocess.PIPE,
                stdout=aio_subprocess.PIPE,
                stderr=aio_subprocess.PIPE,
            )
            _, stderr = await process.communicate(f"{text}\n".encode("utf-8"))

            if process.returncode != 0:
                error = stderr.decode("utf-8", errors="ignore") or "Unknown Piper error"
                logger.error(f"{self} error getting audio: {error}")
                yield ErrorFrame(error=f"Piper error: {error}")
                return

            await self.start_tts_usage_metrics(text)
            yield TTSStartedFrame()

            wav_bytes = output_path.read_bytes()
            CHUNK_SIZE = self.chunk_size

            async def chunk_iterator():
                for idx in range(0, len(wav_bytes), CHUNK_SIZE):
                    yield wav_bytes[idx : idx + CHUNK_SIZE]

            async for frame in self._stream_audio_frames_from_iterator(
                chunk_iterator(), strip_wav_header=True
            ):
                await self.stop_ttfb_metrics()
                yield frame
        except Exception as exc:
            logger.error(f"{self} exception: {exc}")
            yield ErrorFrame(error=f"{self} error: {exc}")
        finally:
            if output_path.exists():
                for attempt in range(5):
                    try:
                        output_path.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        if attempt == 4:
                            logger.warning(
                                f"{self}: Failed to delete temp file {output_path}"
                            )
                        await asyncio.sleep(0.05)
            await self.stop_ttfb_metrics()
            yield TTSStoppedFrame()


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

async def main(config: VoiceLoopConfig = VoiceLoopConfig()):
    print("--- STARTING LOCAL AI (Qwen 3) ---")

    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            min_volume=0.3,
            start_secs=0.1,
            stop_secs=0.2,
            confidence=0.5,
        )
    )

    transport = LocalAudioTransport(
        params=LocalAudioTransportParams(
            audio_out_sample_rate=config.audio_out_sample_rate,
            audio_in_sample_rate=config.audio_in_sample_rate,
            audio_out_enabled=True,
            audio_in_enabled=True,
            vad_analyzer=vad_analyzer,
        )
    )

    mic_logger = FrameLogger(prefix="MIC>", ignored_frame_types=())

    stt = WhisperSTTService(
        model=config.whisper_model,
        device=config.whisper_device,
        compute_type=config.whisper_compute_type,
    )

    llm = OLLamaLLMService(model=config.ollama_model, base_url=config.ollama_url)
    llm_context = OpenAILLMContext()
    if config.persona_prompt.strip():
        llm_context.add_message(
            {
                "role": "system",
                "content": config.persona_prompt.strip(),
            }
        )

    context_pair = llm.create_context_aggregator(llm_context)
    user_context = context_pair.user()
    assistant_params = getattr(
        context_pair.assistant(),
        "_params",
        LLMAssistantAggregatorParams(),
    )
    assistant_context = AssistantPassThroughAggregator(
        context=llm_context, params=assistant_params
    )

    text_cleaner = StatelessTextTransformer(transform_fn=make_streaming_tts_cleaner())
    tts = LocalPiperCLITTSService(
        binary_path=config.piper_binary_path,
        model_path=config.piper_model_path,
        model_config_path=config.piper_model_config_path,
        sample_rate=config.audio_out_sample_rate,
        pause_frame_processing=False,
    )

    runner = PipelineRunner()
    task = PipelineTask(
        pipeline=Pipeline(
            [
                transport.input(),
                mic_logger,
                stt,
                user_context,
                llm,
                assistant_context,
                text_cleaner,
                tts,
                transport.output(),
            ]
        )
    )

    print("--- SERVICES READY. CONNECTING... ---")
    print("--- SPEAK NOW (Say 'Hello' and wait) ---")
    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
