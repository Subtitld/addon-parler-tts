# Parler-TTS Mini v1 add-on for Subtitld

Apache-2.0 prompt-driven TTS based on
[parler-tts/parler-tts-mini-v1](https://huggingface.co/parler-tts/parler-tts-mini-v1).
Heavy: the model is ~2 GB, peak RAM around 4 GB, CPU inference is
~10-30 s per line.

Parler is unusual: it has no preset voice files. Instead, the user
*describes* the voice in plain English ("A female speaker with a
slightly low-pitched voice, clear close-mic recording, no background
noise.") and the model produces speech matching the description.

## Voice ids and consistency

To make this fit Subtitld's voice-id-driven UI, we expose 34
**named consistent speakers** the Parler team trained the model on:

> Jon, Lea, Gary, Jenna, Mike, Laura *(recommended for best quality)*,
> Karen, Rick, Brenda, David, Eileen, Jordan, Yann, Joy, James, Eric,
> Lauren, Rose, Will, Jason, Aaron, Naomie, Alisa, Patrick, Jerry,
> Tina, Bill, Tom, Carol, Barbara, Rebecca, Anna, Bruce, Emily.

Picking the same id across requests yields a stable speaker. Each id
maps to a description template that bakes in the speaker name so the
model picks them up.

Users can override the description entirely via the per-speaker
`voice_description` config field (or the per-request `description`
parameter). Voice cloning from reference audio is **not supported** —
Parler is description-driven only.

## Languages

English only. Multilingual variants are planned upstream but not yet
released as Apache-2.0 weights.

## On Haiku: Indic Parler-TTS

Haiku has no PyTorch, so the Haiku zip is a different build of the add-on,
`parler_tts_haiku/`: [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts)
(AI4Bharat's fine-tune of Parler-TTS, Apache-2.0) on ONNX Runtime, on the
CPU, with only numpy, onnxruntime and tokenizers (Haiku packages, the last
two from hpkg.subtitld.org).

- English and 22 languages of India: Assamese, Bengali, Bodo,
  Chhattisgarhi, Dogri, Gujarati, Hindi, Kannada, Konkani, Maithili,
  Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Sanskrit, Santali,
  Sindhi, Tamil, Telugu and Urdu.
- 69 named speakers (voice ids `indic-<name>`), two recommended per
  language, plus a female and a male voice for the five languages without
  named speakers. The description is still written in English.
- The model is the ONNX export
  [naklitechie/indic-parler-tts-ONNX](https://huggingface.co/naklitechie/indic-parler-tts-ONNX)
  (float32, 4.7 GB), with the DAC 44.1 kHz decoder from
  [onnx-community/dac_44khz-ONNX](https://huggingface.co/onnx-community/dac_44khz-ONNX)
  (MIT) and Flan-T5's tokenizer for the description, all pinned and
  checked by sha256, downloaded on the first line. About 5 GB of memory
  while it speaks.
- `generate.py` ports upstream's `generate()`: the codebook delay pattern,
  top-k 50 sampling at temperature 1, the KV cache across steps.

`python tools/build_haiku.py` builds the zip anywhere (the release workflow
does), with the Haiku voices put into its `manifest.json`.
`tests/test_haiku.py` runs without the model, or speaks a line with
`PARLER_TTS_MODEL_DIR` set to a folder of the model's files.

## Building

```bash
pip install pyinstaller
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
# parler-tts hard-pins transformers==4.46.1; let pip resolve the rest.
pip install parler-tts
pip install "setuptools>=77,<81"   # a full pkg_resources for PyInstaller's hook
pyinstaller parler-tts-addon.spec --distpath dist/
python tools/smoke_synth.py dist/parler-tts-addon/parler-tts-addon   # speaks real lines
```

The release workflow does the same on Linux, macOS and Windows for a tag
`v<version>` matching `manifest.json`, and fails if the frozen add-on can't
speak two real lines.

Up to 1.0.2 no line could be spoken: the bundle lacked audiotools' data
files (`core/templates/headers.html`, read on import), and the DAC codec's
`snake` is compiled with TorchScript on import, which needs the `.py`
source that PyInstaller leaves out. The spec now collects the data and
ships the sources of `dac` and `audiotools`.

The hard pin on `transformers==4.46.1` is upstream's choice — drift
broke Parler in earlier and later versions. We let pip pull it directly
from the package metadata to stay aligned.

## Model storage

Weights are *not* bundled — `from_pretrained()` auto-downloads from
`parler-tts/parler-tts-mini-v1` on first use into the standard HuggingFace
cache. ~2.2 GB on disk.

## License

Wrapper code: Apache-2.0. Parler-TTS Mini v1 weights: Apache-2.0 —
commercial use is permitted, no extra license needed. (The "Mini v1
Jenny" sibling repo has a Jenny dataset attribution clause; we
deliberately default to the plain Mini v1 to keep things simple.)
