"""Where the Haiku build's model comes from.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Indic Parler-TTS (ai4bharat/indic-parler-tts, Apache-2.0) as ONNX, exported
by naklitechie/indic-parler-tts-ONNX; the DAC 44.1 kHz decoder (descript,
MIT) as ONNX from onnx-community/dac_44khz-ONNX; Flan-T5's tokenizer
(google/flan-t5-large, Apache-2.0) for the description. All pinned to a
revision, checked by size and sha256, downloaded into the host's model
cache on the first line.
"""

from __future__ import annotations

import os

ENV_PREFIX = 'PARLER_TTS'

# Which export: '' is float32 (4.7 GB, the reference), '_fp16' half the
# download with float32 inputs and outputs.
PRECISION = os.environ.get('PARLER_TTS_PRECISION', '')
if PRECISION not in ('', '_fp16'):
    PRECISION = ''

INDIC_REPO = 'naklitechie/indic-parler-tts-ONNX'
INDIC_REVISION = 'd4598da15f7085dc41f697e26e2bc6e944bb1a22'
DAC_REPO = 'onnx-community/dac_44khz-ONNX'
DAC_REVISION = 'c831ed0363c5e97ab0026399fe0ecb01f7a392bd'
T5_REPO = 'google/flan-t5-large'
T5_REVISION = '0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a'

# (repo, revision, path in the repo, local name, bytes, sha256)
_INDIC = {
    '': (
        ('text_encoder.onnx', 2476571, '200187fa4148ddbd6b6a3edeb82cf7b4812fece9302a5a1934b3082bb5093bf5'),
        ('text_encoder.onnx.data', 1364983808, '1fffdcffc587047ce0fd69b6e3577087097decd2b98d7e994d29b9928a206e94'),
        ('decoder_model.onnx', 3401863, '45e9d50f483015207dba00e0373d1dfb255a5bceb6002e5756c86fe6962700da'),
        ('decoder_model.onnx.data', 2080415744, '029c8a9fd562e0fd4ff0513df3d7cea951277becc759ff497aed0c15d3774c53'),
        ('decoder_with_past_model.onnx', 2246622, '9504153915896e9e0ae7d20e8ae7bc558c71606c4f185f5dd13904a5c3350ebf'),
        ('decoder_with_past_model.onnx.data', 1306001408, '26b7597ba133486e0c3223b47154b8955f491d6214071c72404039c43e663e2d'),
    ),
    '_fp16': (
        ('text_encoder_fp16.onnx', 2477904, '8ad2e2005e5246089ca7c053f616ac1eee34976f72028bc15ce171d39c10afe9'),
        ('text_encoder_fp16.onnx.data', 682462208, '88fd6c22d25e3d4110004797103f5245bb24fe422bb22420ecd04064b3403983'),
        ('decoder_model_fp16.onnx', 3422930, 'af3eeab450dbb84eb8ca1d78ab4006222c9b00e63f63dd0b5cd1c87d78d9f3f4'),
        ('decoder_model_fp16.onnx.data', 1039902720, 'b35d68816484da65dced7637b2231b4211be9a4f11ed575bbd31d023e8c777da'),
        ('decoder_with_past_model_fp16.onnx', 2312741, 'e732f286771a4d99bc0f5073ec3ebfe899dcfb8446540c904d515c878c86e0b8'),
        ('decoder_with_past_model_fp16.onnx.data', 652695552, 'cc50846744bf415c0991729c3daff9d318ddf14beb9caf97662034ebac1b16e5'),
    ),
}

MODEL_DIRNAME = 'indic-parler-tts-onnx'


def files(precision: str = PRECISION) -> tuple[tuple[str, str, str, str, int, str], ...]:
    out = [(INDIC_REPO, INDIC_REVISION, name, name, size, sha) for name, size, sha in _INDIC[precision]]
    out += [
        (INDIC_REPO, INDIC_REVISION, 'tokenizer.json', 'tokenizer.json', 10272460,
         '8b5f3a5080f95e5333930b57181cd2a9bf387632bd7b277af5d4fea59acb58de'),
        (DAC_REPO, DAC_REVISION, 'onnx/decoder_model.onnx', 'dac_decoder.onnx', 217114975,
         'df9d3700d34b96223fe6b985ce3a0219409c4677e54300a697a1246a9504af44'),
        (T5_REPO, T5_REVISION, 'tokenizer.json', 't5_tokenizer.json', 2424064,
         'fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a'),
    ]
    return tuple(out)


def stamp(precision: str = PRECISION) -> str:
    """What the folder's marker says once every file has checked out."""
    return f'{INDIC_REVISION}{precision}/{DAC_REVISION}/{T5_REVISION}'


# Memory, for the messages (float32: about 5 GB while it speaks).
RAM_GB = 5.0
