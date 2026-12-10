"""The Haiku build (parler_tts_haiku): everything that needs no model.

With PARLER_TTS_MODEL_DIR set to a folder holding the files spec.files()
names, test_speaks also speaks a line through the protocol.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from parler_tts_haiku import __version__, engine, spec, voices  # noqa: E402
from parler_tts_haiku.generate import BOS, NUM_CODEBOOKS, PAD, delay_pattern_bos, sample_top_k, undelay  # noqa: E402
import build_haiku  # noqa: E402

MANIFEST = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))


def test_versions_agree():
    assert MANIFEST['version'] == __version__
    text = (ROOT / 'parler_tts_addon.py').read_text(encoding='utf-8')
    assert f"VERSION = '{__version__}'" in text


def test_haiku_platform_and_packages():
    assert 'haiku' in MANIFEST['platforms']
    assert MANIFEST['haiku_packages'][0] == 'python3.14'
    assert {'numpy_python3.14', 'onnxruntime_python3.14', 'tokenizers_python3.14'} <= set(MANIFEST['haiku_packages'])


def test_haiku_manifest_voices():
    manifest = build_haiku.haiku_manifest(MANIFEST)
    ids = [v['id'] for v in manifest['voices']]
    assert len(ids) == len(set(ids))
    named = sum(len(names) for _l, names, _r in voices.SPEAKERS.values())
    assert named == 69
    assert len(ids) == named + 2 * len(voices.UNNAMED)
    assert set(manifest['languages']) == {v['language'] for v in manifest['voices']}
    assert 'en' in manifest['languages'] and 'hi' in manifest['languages']
    assert 'device' not in json.dumps(manifest['config_schema'])
    assert manifest['executable'] == MANIFEST['executable']


def test_descriptions():
    assert voices.description_for('indic-thoma').startswith('Thoma speaks')
    assert voices.description_for('indic-riya').startswith('Riya speaks')
    assert voices.description_for('indic-riya-en').startswith('Riya speaks')
    assert voices.description_for('indic-ur-female').startswith('A female speaker')
    assert voices.description_for('indic-kok-male').startswith('A male speaker')
    assert voices.description_for('parler-jon') is None
    assert voices.description_for('indic-thoma', 'A calm voice.') == 'A calm voice.'


def test_delay_pattern():
    assert delay_pattern_bos(1).tolist() == [False] + [True] * 8
    assert not delay_pattern_bos(NUM_CODEBOOKS).any()
    # Three frames, delayed: codebook k's frame f at column f + k + 1.
    frames = np.arange(3 * NUM_CODEBOOKS).reshape(NUM_CODEBOOKS, 3) % 1000
    length = 3 + NUM_CODEBOOKS + 1
    codes = np.full((NUM_CODEBOOKS, length), PAD)
    for k in range(NUM_CODEBOOKS):
        codes[k, :k + 1] = BOS
        codes[k, k + 1:k + 4] = frames[k]
    # one more step after the last frame: every row at EOS/PAD
    assert undelay(codes[:, :length - 1]).tolist() == frames.tolist()
    assert undelay(codes).tolist() == frames.tolist()


def test_sample_top_k_keeps_to_the_top():
    rng = np.random.default_rng(0)
    logits = np.full((4, 1088), -1e9, dtype=np.float32)
    logits[:, 7] = 0.0
    assert sample_top_k(logits, rng).tolist() == [7] * 4
    logits = np.random.default_rng(1).normal(size=(9, 1088)).astype(np.float32)
    top = np.argsort(-logits, axis=-1)[:, :50]
    picks = sample_top_k(logits, rng)
    assert all(p in row for p, row in zip(picks, top))


def test_spec_files_pinned():
    for precision in ('', '_fp16'):
        entries = spec.files(precision)
        locals_ = [e[3] for e in entries]
        assert len(locals_) == len(set(locals_))
        for repo, revision, _name, _local, size, sha in entries:
            assert len(revision) == 40 and size > 0 and len(sha) == 64
        files = engine.model_files(Path('/m'), precision)
        assert {p.name for p in vars(files).values()} <= set(locals_)


def test_weights_present_needs_the_marker(tmp_path, monkeypatch):
    monkeypatch.delenv('PARLER_TTS_MODEL_DIR', raising=False)
    assert not engine.weights_present(tmp_path)
    assert engine.missing_bytes(tmp_path) == sum(e[4] for e in spec.files())


def _run(lines: list[dict], env: dict | None = None, timeout: int = 60) -> list[dict]:
    feed = ''.join(json.dumps(line) + '\n' for line in lines)
    proc = subprocess.run([sys.executable, '-m', 'parler_tts_haiku'], input=feed, capture_output=True,
                          text=True, cwd=ROOT, timeout=timeout, env={**os.environ, **(env or {})})
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_protocol_hello_and_errors(tmp_path):
    frames = _run([
        {'type': 'ready'},
        {'type': 'tts.synthesize', 'id': 'a', 'params': {'text': 'hi', 'voice': 'indic-thoma'}},
        {'type': 'tts.synthesize', 'id': 'b', 'params': {'text': 'hi', 'voice': 'parler-jon',
                                                         'output_path': str(tmp_path / 'b.wav')}},
        {'type': 'nope', 'id': 'c'},
        {'type': 'shutdown'},
    ])
    hello = frames[0]
    assert hello['type'] == 'hello' and hello['addon'] == 'parler-tts' and hello['version'] == __version__
    assert len(hello['capabilities'][0]['voices']) == len(voices.voices())
    errors = {f['id']: f['data']['code'] for f in frames if f.get('type') == 'error'}
    assert errors.get('a') == 'bad_params'
    assert errors.get('b') == 'unsupported_voice'
    assert errors.get('c') == 'bad_params'


@pytest.mark.skipif(not os.environ.get('PARLER_TTS_MODEL_DIR'), reason='needs PARLER_TTS_MODEL_DIR')
def test_speaks(tmp_path):
    out = tmp_path / 'line.wav'
    frames = _run([{'type': 'tts.synthesize', 'id': 'x',
                    'params': {'text': 'Good morning, everyone.', 'voice': 'indic-mary',
                               'output_path': str(out), 'seed': 1}}], timeout=1800)
    results = [f for f in frames if f.get('type') == 'result']
    assert results, frames[-3:]
    with wave.open(str(out)) as w:
        assert w.getframerate() == 44100
        assert 0.5 < w.getnframes() / 44100 < 10


def test_genders_cover_the_named_speakers():
    names = {n for _l, names, _r in voices.SPEAKERS.values() for n in names}
    assert set(voices.GENDER) <= names
    assert names - set(voices.GENDER) == {'Kiran'}
    labels = {v['id']: v['display_name'] for v in voices.voices()}
    assert labels['indic-thoma'] == 'Thoma, male (English, recommended)'
    assert labels['indic-mary'] == 'Mary, female (English, recommended)'
    assert voices.description_for('indic-mary').startswith('Mary speaks')
