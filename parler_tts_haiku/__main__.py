"""Parler-TTS add-on for Subtitld, Haiku build: the JSON-line protocol.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Serves `tts.synthesize` with Indic Parler-TTS on ONNX Runtime, on the CPU
(see generate.py). The model (about 4.7 GB) downloads on the first line,
into the host's model cache; nothing else leaves the machine.

Wire format: one JSON object per line on stdin/stdout, the same as the other
platforms' build (parler_tts_addon.py). Stderr is free-form logging.

    request   {type: tts.synthesize, id, params: {text, voice, output_path,
               description?, seed?}}
    progress  {value, message}
    result    {path, duration_sec, sample_rate, channels}: 16-bit mono WAV, 44.1 kHz

Settings (Configure, passed as PARLER_TTS_<KEY>): voice_description, a
description used instead of the voice's own; device is ignored (CPU only).
PARLER_TTS_THREADS sets ONNX Runtime's threads (0: the cores).

One line at a time; a second waits for the first. A cancel stops a line
between two decoder steps, or stops the download, which resumes next time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import wave
from pathlib import Path

from parler_tts_haiku import ADDON_ID, PROTOCOL_VERSION, __version__, engine, voices
from parler_tts_haiku.generate import FRAME_RATE, MAX_LENGTH, SAMPLE_RATE, Cancelled

log = logging.getLogger('parler-tts')

TASK = 'tts.synthesize'

# stdout is the protocol channel; anything a library prints goes to stderr.
_protocol_out = sys.stdout
_write_lock = threading.Lock()

_model = None
_model_lock = threading.Lock()      # one line at a time
_cancelled: set[str] = set()
_cancel_lock = threading.Lock()


def write_frame(frame: dict) -> None:
    line = json.dumps(frame, ensure_ascii=False)
    with _write_lock:
        _protocol_out.write(line + '\n')
        _protocol_out.flush()


def emit_progress(rid: str, value: float, message: str = '') -> None:
    write_frame({'id': rid, 'type': 'progress',
                 'data': {'value': max(0.0, min(1.0, float(value))), 'message': message}})


def emit_error(rid: str, code: str, message: str, retryable: bool = False) -> None:
    write_frame({'id': rid, 'type': 'error',
                 'data': {'code': code, 'message': message, 'retryable': retryable}})


def emit_result(rid: str, data: dict) -> None:
    write_frame({'id': rid, 'type': 'result', 'data': data})


def _is_cancelled(rid: str) -> bool:
    with _cancel_lock:
        return rid in _cancelled


def _forget(rid: str) -> None:
    with _cancel_lock:
        _cancelled.discard(rid)


def write_wav(path: str, samples, rate: int = SAMPLE_RATE) -> float:
    """16-bit mono WAV; returns its length in seconds."""
    import numpy as np
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype('<i2')
    with wave.open(path, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())
    return len(pcm) / float(rate)


def expected_steps(text: str) -> int:
    """A guess at the decoder steps a line takes, for progress: ~14 characters a second."""
    return max(60, min(MAX_LENGTH, int(len(text) / 14.0 * FRAME_RATE) + 9))


def _size(count: int) -> str:
    return f'{count / 1e9:.2f} GB' if count >= 1e9 else f'{count / 1e6:.0f} MB'


def _load(rid: str):
    global _model
    if _model is not None:
        return _model
    folder = engine.model_dir()
    if not engine.weights_present(folder):
        emit_progress(rid, 0.0, f'Downloading Indic Parler-TTS ({_size(engine.missing_bytes(folder))}, once)...')
        last = [0.0]

        def on_progress(done: int, total: int) -> None:
            now = time.monotonic()
            if now - last[0] >= 1.0 or done == total:
                last[0] = now
                emit_progress(rid, 0.3 * done / max(total, 1),
                              f'Downloading Indic Parler-TTS: {_size(done)} of {_size(total)}')

        engine.ensure_weights(folder, on_progress, lambda: _is_cancelled(rid))
    emit_progress(rid, 0.3, 'Loading Indic Parler-TTS...')
    from parler_tts_haiku.generate import ParlerOnnx
    _model = ParlerOnnx(engine.model_files(folder), threads=engine.default_threads())
    return _model


def handle_synthesize(rid: str, params: dict, defaults: dict) -> None:
    text = (params.get('text') or '').strip()
    voice = params.get('voice') or ''
    output_path = params.get('output_path') or ''
    if not text or not voice or not output_path:
        emit_error(rid, 'bad_params', 'text, voice, and output_path are all required')
        return
    description = voices.description_for(voice, params.get('description') or defaults.get('voice_description') or '')
    if description is None:
        emit_error(rid, 'unsupported_voice', f'unknown voice id: {voice!r}')
        return
    seed = params.get('seed')
    try:
        seed = int(seed) if seed not in (None, '') else None
    except (TypeError, ValueError):
        seed = None

    with _model_lock:
        try:
            if _is_cancelled(rid):
                raise Cancelled()
            model = _load(rid)
            steps = expected_steps(text)
            last = [0.0]

            def on_step(step: int) -> None:
                now = time.monotonic()
                if now - last[0] >= 1.0:
                    last[0] = now
                    emit_progress(rid, 0.35 + 0.6 * min(step / steps, 0.98), 'Speaking...')

            emit_progress(rid, 0.35, 'Speaking...')
            log.info('voice %s: %s', voice, description)
            started = time.monotonic()
            samples = model.synthesize(description, text, seed=seed, progress=on_step,
                                       cancel=lambda: _is_cancelled(rid))
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            duration = write_wav(output_path, samples)
            log.info('%.1f s of speech in %.1f s', duration, time.monotonic() - started)
        except Cancelled:
            emit_error(rid, 'cancelled', 'cancelled')
            return
        except engine.DownloadError as exc:
            emit_error(rid, 'network_unavailable', str(exc), retryable=True)
            return
        except MemoryError:
            emit_error(rid, 'oom', f'out of memory: Indic Parler-TTS needs about {engine.spec.RAM_GB:.0f} GB')
            return
        except Exception as exc:  # noqa: BLE001 - reported to the host
            log.exception('synthesis failed')
            emit_error(rid, 'internal', f'synthesize failed: {exc}')
            return
        finally:
            _forget(rid)

    if duration <= 0.0:
        emit_error(rid, 'internal', 'the model gave no speech for this line; try again')
        return
    emit_progress(rid, 0.99, 'Finalizing...')
    emit_result(rid, {'path': output_path, 'duration_sec': duration,
                      'sample_rate': SAMPLE_RATE, 'channels': 1})


def hello() -> dict:
    return {
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': __version__,
        'capabilities': [{'task': TASK, 'languages': voices.languages(),
                          'voices': voices.voices(), 'voice_clone': False}],
    }


def main() -> int:
    sys.stdout = sys.stderr
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format='[parler-tts] %(levelname)s %(message)s')
    defaults = {'voice_description': os.environ.get('PARLER_TTS_VOICE_DESCRIPTION') or ''}
    write_frame(hello())

    # numpy and ONNX Runtime load here, in the main thread, before any request.
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except Exception:
        log.exception('a runtime import failed')   # reported per request

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            frame = json.loads(raw)
        except json.JSONDecodeError:
            continue
        ftype = frame.get('type')
        rid = frame.get('id', '')
        if ftype == 'shutdown':
            log.info('shutdown received; exiting')
            return 0
        if ftype == 'cancel':
            target = (frame.get('data') or {}).get('target') or frame.get('target')
            if target:
                with _cancel_lock:
                    _cancelled.add(target)
            continue
        if ftype == TASK:
            threading.Thread(target=handle_synthesize,
                             args=(rid, frame.get('params') or {}, defaults), daemon=True).start()
            continue
        if not rid:
            continue    # host control frames (`ready`) need no answer
        emit_error(rid, 'bad_params', f'unknown request type: {ftype!r}')
    return 0


if __name__ == '__main__':
    code = main()
    sys.stderr.flush()
    os._exit(code)
