"""Build the Haiku release zip.

    python3 tools/build_haiku.py [--out DIR]

PyInstaller has no Haiku bootloader, and Haiku has no PyTorch, so on Haiku
the add-on is parler_tts_haiku (Indic Parler-TTS on ONNX Runtime), not
frozen: it runs on HaikuPorts' Python. The zip holds, under the folder the
manifest's `executable` names:

    bin/parler-tts-addon   shell launcher (the manifest's executable)
    bin/boot.py            puts app/ on sys.path, calls main()
    bin/app/               parler_tts_haiku

plus manifest.json, LICENSE and README.md at the root, as on the other
platforms. numpy, ONNX Runtime and tokenizers come from the Haiku packages
the manifest lists in `haiku_packages` (the last two from hpkg.subtitld.org);
Subtitld checks they are installed and offers to install the missing ones.

The zip's manifest.json is the repository's with what differs on Haiku put
in (HAIKU_OVERRIDES, and the voices and languages from voices.py): Haiku
speaks Indic Parler-TTS's 69 named speakers, in English and 22 languages of
India, where the other platforms speak Parler-TTS Mini v1's 34, in English.

The add-on is pure Python, so the zip builds anywhere, which is how the
release workflow builds it. The model downloads on first use.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parler_tts_haiku import __version__, voices  # noqa: E402

PLATFORM_LABEL = 'haiku-x86_64'
PACKAGE = 'parler_tts_haiku'

LAUNCHER = '''#!/bin/sh
# Subtitld add-on launcher for Haiku: runs the add-on on HaikuPorts' Python.
# Shell builtins and the package's own path only: the add-on may be started
# with a PATH that has neither dirname nor Python on it.
case $0 in */*) here=${{0%/*}} ;; *) here=. ;; esac
here=$(cd "$here" && pwd -P)
exec /boot/system/bin/{python} -I "$here/boot.py" "$@"
'''

# -I: no PYTHONPATH, user site or script folder from whoever started us.
BOOT = '''import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'app')]
sys.argv[0] = os.path.join(here, {exe_name!r})

from parler_tts_haiku.__main__ import main

code = main()
sys.stderr.flush()
os._exit(code)
'''

HAIKU_OVERRIDES = {
    'display_name': 'Indic Parler-TTS (offline, prompt-driven)',
    'summary': ('Apache-2.0 prompt-driven TTS, the Haiku build: Indic Parler-TTS on ONNX Runtime, '
                'on the CPU. English and 22 languages of India, 69 named speakers + free-form voice '
                'description. 4.7 GB model downloaded on first use, about 5 GB of memory, '
                'many times slower than the line plays.'),
    'license': ('Apache-2.0 (wrapper) + Apache-2.0 (Indic Parler-TTS weights, ONNX export by '
                'naklitechie; Flan-T5 tokenizer) + MIT (DAC 44 kHz decoder)'),
    'compute': 'cpu',
    'gpu': 'none',
    'models': [
        {'id': 'indic-parler-tts-onnx', 'repo': 'naklitechie/indic-parler-tts-ONNX', 'size_mb': 4760,
         'bundled': False},
    ],
    'disk_required_mb': 6144,
    'ram_required_mb': 6144,
    'config_schema': {'fields': [{
        'key': 'voice_description',
        'type': 'string',
        'label': 'Default voice description',
        'help': ("Plain-English prompt, in English whatever the language spoken: 'A female speaker "
                 "with a slightly low-pitched voice, clear close-mic recording, no background noise.' "
                 "Per-speaker overrides set in the speaker panel take precedence."),
    }]},
}


def haiku_manifest(manifest: dict) -> dict:
    out = dict(manifest)
    out.update(HAIKU_OVERRIDES)
    out['voices'] = voices.voices()
    out['languages'] = voices.languages()
    return out


def _python_for(manifest: dict) -> str:
    for name in manifest.get('haiku_packages') or []:
        if name.startswith('python3.') and '_' not in name:
            return name
    raise SystemExit('FATAL: manifest.json haiku_packages names no python3.x package')


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding='utf-8', newline='\n')
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _zip(folder: Path, archive: Path) -> None:
    """Zip `folder`'s contents, keeping Unix modes (the launcher must stay executable)."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(folder).as_posix())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT, help='where the zip goes (default: repo root)')
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    if 'haiku' not in (manifest.get('platforms') or []):
        raise SystemExit('FATAL: manifest.json platforms has no "haiku"')
    if manifest['version'] != __version__:
        raise SystemExit(f'FATAL: manifest.json is {manifest["version"]}, {PACKAGE} is {__version__}')

    exe_rel = Path(manifest['executable'])
    staging = ROOT / 'release-staging-haiku'
    shutil.rmtree(staging, ignore_errors=True)
    bundle = staging / exe_rel.parent
    (bundle / 'app').mkdir(parents=True)
    shutil.copytree(ROOT / PACKAGE, bundle / 'app' / PACKAGE,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    _write(bundle / exe_rel.name, LAUNCHER.format(python=_python_for(manifest)), executable=True)
    _write(bundle / 'boot.py', BOOT.format(exe_name=exe_rel.name))

    _write(staging / 'manifest.json', json.dumps(haiku_manifest(manifest), indent=2, ensure_ascii=False) + '\n')
    for name in ('LICENSE', 'README.md'):
        shutil.copy2(ROOT / name, staging / name)

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f'{manifest["id"]}-{manifest["version"]}-{PLATFORM_LABEL}.zip'
    archive.unlink(missing_ok=True)
    _zip(staging, archive)
    print(archive)
    return 0


if __name__ == '__main__':
    sys.exit(main())
