"""The Haiku build's model files: where they live, and fetching them.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Adapted from the audio-separator add-on's Haiku build: urllib only, resumable
(.part files), every file checked by size and sha256, a marker written once
all of them have checked out.
"""

from __future__ import annotations

import hashlib
import logging
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from parler_tts_haiku import ADDON_ID, __version__, spec
from parler_tts_haiku.generate import Cancelled, Files

log = logging.getLogger('parler-tts')

_CHUNK = 1 << 20
_VERIFIED = '.verified'


class DownloadError(Exception):
    """The model could not be fetched or did not check out."""


def cache_root() -> Path:
    """$SUBTITLD_MODELS_DIR/<add-on id>."""
    base = (os.environ.get('SUBTITLD_MODELS_DIR') or '').strip()
    root = Path(os.path.expanduser(base)) if base else Path.home() / '.cache' / 'subtitld' / 'models'
    return root / ADDON_ID


def _user_folder() -> str:
    return (os.environ.get(f'{spec.ENV_PREFIX}_MODEL_DIR') or '').strip()


def model_dir() -> Path:
    if _user_folder():
        return Path(os.path.expanduser(_user_folder()))
    return cache_root() / spec.MODEL_DIRNAME


def model_files(folder: Path, precision: str = spec.PRECISION) -> Files:
    return Files(
        text_encoder=folder / f'text_encoder{precision}.onnx',
        decoder=folder / f'decoder_model{precision}.onnx',
        decoder_with_past=folder / f'decoder_with_past_model{precision}.onnx',
        dac_decoder=folder / 'dac_decoder.onnx',
        prompt_tokenizer=folder / 'tokenizer.json',
        description_tokenizer=folder / 't5_tokenizer.json',
    )


def weights_present(folder: Path) -> bool:
    """True when every file is there at its size, checked once by sha256."""
    entries = spec.files()
    if _user_folder():
        return all((folder / local).is_file() for _r, _v, _n, local, _s, _h in entries)
    try:
        if (folder / _VERIFIED).read_text(encoding='utf-8').strip() != spec.stamp():
            return False
    except OSError:
        return False
    return all((folder / local).is_file() and (folder / local).stat().st_size == size
               for _r, _v, _n, local, size, _h in entries)


def missing_bytes(folder: Path) -> int:
    """Bytes still to download, counting partial files as progress."""
    total = 0
    for _r, _v, _n, local, size, _h in spec.files():
        path = folder / local
        if path.is_file() and path.stat().st_size == size:
            continue
        part = folder / (local + '.part')
        have = part.stat().st_size if part.is_file() else 0
        total += max(0, size - have)
    return total


def _sha256(path: Path, cancel: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(_CHUNK * 8):
            if cancel():
                raise Cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path, size: int, sha256: str,
           on_bytes: Callable[[int], None], cancel: Callable[[], bool]) -> None:
    part = dest.with_name(dest.name + '.part')
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {'User-Agent': f'subtitld-{ADDON_ID}-addon/{__version__}'}
        if have:
            headers['Range'] = f'bytes={have}-'
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60, context=ssl.create_default_context()) as response:
                if have and response.status != 206:
                    have = 0  # the server ignored the range: start over
                on_bytes(have)
                with part.open('ab' if have else 'wb') as out:
                    while chunk := response.read(_CHUNK):
                        if cancel():
                            raise Cancelled()
                        out.write(chunk)
                        on_bytes(len(chunk))
        except urllib.error.HTTPError as exc:
            raise DownloadError(f'{dest.name}: HTTP {exc.code} from {url}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise DownloadError(f'{dest.name}: {getattr(exc, "reason", exc)}') from exc
    got = part.stat().st_size
    if got != size:
        raise DownloadError(f'{dest.name}: got {got:,} bytes, expected {size:,}. Try again to resume.')
    if _sha256(part, cancel) != sha256:
        part.unlink()
        raise DownloadError(f'{dest.name} does not match its pinned sha256; the download was discarded.')
    os.replace(part, dest)


def ensure_weights(folder: Path, progress: Callable[[int, int], None],
                   cancel: Callable[[], bool]) -> None:
    """Download whatever is missing. `progress(done, total)` is in bytes."""
    if weights_present(folder):
        return
    entries = spec.files()
    if _user_folder():
        missing = [local for _r, _v, _n, local, _s, _h in entries if not (folder / local).is_file()]
        raise DownloadError(f'{spec.ENV_PREFIX}_MODEL_DIR={folder} lacks {", ".join(missing)}')
    folder.mkdir(parents=True, exist_ok=True)
    endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co').rstrip('/')
    total = missing_bytes(folder)
    done = 0

    def on_bytes(count: int) -> None:
        nonlocal done
        done += count
        progress(min(done, total), total)

    for repo, revision, name, local, size, sha256 in entries:
        dest = folder / local
        if dest.is_file() and dest.stat().st_size == size and _sha256(dest, cancel) == sha256:
            continue
        part = folder / (local + '.part')
        done -= part.stat().st_size if part.is_file() else 0  # _fetch reports them again
        url = f'{endpoint}/{repo}/resolve/{revision}/{name}'
        log.info('fetching %s (%s bytes)', url, f'{size:,}')
        _fetch(url, dest, size, sha256, on_bytes, cancel)
    (folder / _VERIFIED).write_text(spec.stamp() + '\n', encoding='utf-8')


def default_threads() -> int:
    """The cores, as ONNX Runtime would pick them; PARLER_TTS_THREADS overrides."""
    try:
        wanted = int(os.environ.get(f'{spec.ENV_PREFIX}_THREADS') or 0)
    except ValueError:
        wanted = 0
    return wanted if wanted > 0 else 0
