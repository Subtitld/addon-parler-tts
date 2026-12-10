"""Parler-TTS add-on for Subtitld: its Haiku build.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

On Linux, macOS and Windows the add-on is parler_tts_addon.py: Parler-TTS
Mini v1 on PyTorch, frozen. Haiku has no PyTorch, so there the add-on is this
package: Indic Parler-TTS (English and 22 languages of India) on ONNX
Runtime, run on HaikuPorts' Python (tools/build_haiku.py). It also runs from
source anywhere numpy, onnxruntime and tokenizers are installed
(`python -m parler_tts_haiku`), which is how it is tested.
"""

__version__ = '26.12.1'
ADDON_ID = 'parler-tts'
PROTOCOL_VERSION = 1
