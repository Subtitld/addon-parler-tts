"""Indic Parler-TTS on ONNX Runtime: description + text in, 44.1 kHz audio out.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

A port of what `ParlerTTSForConditionalGeneration.generate` does
(huggingface/parler-tts, modeling_parler_tts.py), on the ONNX export of
ai4bharat/indic-parler-tts (naklitechie/indic-parler-tts-ONNX) and the DAC
44.1 kHz decoder (onnx-community/dac_44khz-ONNX). numpy, onnxruntime and
tokenizers only.

- The description goes through Flan-T5's tokenizer and the T5 encoder; the
  text through the model's own (Llama) tokenizer, whose embeddings the
  decoder puts in front of the audio codes (`prompt_cross_attention` is off).
- The decoder predicts 9 DAC codebooks a step, each one step behind the one
  before (the "delay pattern"): at step t, codebook k is still its BOS while
  t <= k, and it ends (EOS) k steps after the first.
- Sampling as upstream's defaults: temperature 1, top-k 50.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

NUM_CODEBOOKS = 9
BOS = 1025                 # decoder_start_token_id / bos_token_id
PAD = EOS = 1024           # pad_token_id / eos_token_id
CODEBOOK_SIZE = 1024       # DAC codes are 0..1023
MAX_LENGTH = 2610          # generation_config.max_length (about 30 s)
SAMPLE_RATE = 44100
FRAME_RATE = SAMPLE_RATE / 512   # DAC 44 kHz hop: 86.13 codes a second
TOP_K = 50


class Cancelled(Exception):
    """The caller's cancel() said stop."""


@dataclass
class Files:
    """The ONNX graphs and tokenizers, one precision chosen."""
    text_encoder: Path
    decoder: Path
    decoder_with_past: Path
    dac_decoder: Path
    prompt_tokenizer: Path        # tokenizer.json of indic-parler-tts (Llama)
    description_tokenizer: Path   # tokenizer.json of google/flan-t5-large


def delay_pattern_bos(step: int) -> np.ndarray:
    """Which codebooks are still forced to BOS at decoder position `step`."""
    return np.arange(NUM_CODEBOOKS) >= step


def undelay(codes: np.ndarray) -> np.ndarray:
    """The decoder's delayed [9, L] columns (BOS column first) back to [9, frames] DAC codes.

    Codebook k's frame f sits at column f + k + 1. A frame where any
    codebook holds a special token (BOS, PAD/EOS: >= 1024) is dropped, as
    upstream's decode does.
    """
    length = codes.shape[1]
    frames = length - NUM_CODEBOOKS
    if frames <= 0:
        return np.zeros((NUM_CODEBOOKS, 0), dtype=np.int64)
    out = np.stack([codes[k, k + 1:k + 1 + frames] for k in range(NUM_CODEBOOKS)])
    keep = (out < CODEBOOK_SIZE).all(axis=0)
    return out[:, keep].astype(np.int64)


def sample_top_k(logits: np.ndarray, rng: np.random.Generator, top_k: int = TOP_K,
                 temperature: float = 1.0) -> np.ndarray:
    """One token per row of `logits` [rows, vocab]: temperature, then top-k, then a draw."""
    scores = logits.astype(np.float64) / max(temperature, 1e-5)
    k = min(top_k, scores.shape[-1])
    idx = np.argpartition(-scores, k - 1, axis=-1)[:, :k]
    top = np.take_along_axis(scores, idx, axis=-1)
    top -= top.max(axis=-1, keepdims=True)
    probs = np.exp(top)
    probs /= probs.sum(axis=-1, keepdims=True)
    picks = np.array([rng.choice(k, p=p) for p in probs])
    return idx[np.arange(idx.shape[0]), picks].astype(np.int64)


class ParlerOnnx:
    """The four ONNX sessions and two tokenizers, loaded once."""

    def __init__(self, files: Files, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ['CPUExecutionProvider']

        def session(path: Path):
            return ort.InferenceSession(str(path), options, providers=providers)

        self.text_encoder = session(files.text_encoder)
        self.decoder = session(files.decoder)
        self.decoder_with_past = session(files.decoder_with_past)
        self.dac = session(files.dac_decoder)
        self.prompt_tokenizer = Tokenizer.from_file(str(files.prompt_tokenizer))
        self.description_tokenizer = Tokenizer.from_file(str(files.description_tokenizer))

        # present.<i>.<...> out of a step goes back in as past_key_values.<i>.<...>
        past_inputs = {i.name for i in self.decoder_with_past.get_inputs()}
        self._present_names = [o.name for o in self.decoder.get_outputs() if o.name.startswith('present.')]
        self._feed_name = {name: 'past_key_values.' + name[len('present.'):] for name in self._present_names}
        missing = [v for v in self._feed_name.values() if v not in past_inputs]
        if missing:
            raise RuntimeError(f'decoder_with_past lacks inputs {missing[:3]}...')
        self._past_present = [o.name for o in self.decoder_with_past.get_outputs() if o.name.startswith('present.')]
        self._dac_input = self.dac.get_inputs()[0].name

    # ------------------------------------------------------------------
    def encode_description(self, description: str) -> tuple[np.ndarray, np.ndarray]:
        ids = self.description_tokenizer.encode(description).ids
        input_ids = np.array([ids], dtype=np.int64)
        mask = np.ones_like(input_ids)
        hidden = self.text_encoder.run(['last_hidden_state'],
                                       {'input_ids': input_ids, 'attention_mask': mask})[0]
        return hidden, mask

    def prompt_ids(self, text: str) -> np.ndarray:
        return np.array([self.prompt_tokenizer.encode(text).ids], dtype=np.int64)

    # ------------------------------------------------------------------
    def generate_codes(self, description: str, text: str, *, seed: int | None = None,
                       max_steps: int = MAX_LENGTH - 1, temperature: float = 1.0,
                       progress: Callable[[int], None] | None = None,
                       cancel: Callable[[], bool] | None = None) -> np.ndarray:
        """The delayed codes [9, L], BOS column first."""
        rng = np.random.default_rng(seed)
        enc_hidden, enc_mask = self.encode_description(description)
        prompt = self.prompt_ids(text)
        prompt_len = prompt.shape[1]

        columns = [np.full(NUM_CODEBOOKS, BOS, dtype=np.int64)]
        outputs = self.decoder.run(['logits'] + self._present_names, {
            'codec_input_ids': columns[0].reshape(1, NUM_CODEBOOKS, 1),
            'prompt_input_ids': prompt,
            'prompt_attention_mask': np.ones_like(prompt),
            'encoder_hidden_states': enc_hidden,
            'encoder_attention_mask': enc_mask,
        })
        logits = outputs[0][:, -1, :]                 # [9, vocab]
        past = dict(zip(self._present_names, outputs[1:]))
        finished = np.zeros(NUM_CODEBOOKS, dtype=bool)

        for step in range(1, max_steps + 1):
            if cancel is not None and cancel():
                raise Cancelled()
            tokens = sample_top_k(logits, rng, temperature=temperature)
            tokens = np.where(delay_pattern_bos(step), BOS, tokens)
            tokens = np.where(finished, PAD, tokens)
            finished |= tokens == EOS
            columns.append(tokens)
            if progress is not None:
                progress(step)
            if finished.all():
                break
            feed = {self._feed_name[name]: value for name, value in past.items()}
            feed.update({
                'codec_input_ids': tokens.reshape(1, NUM_CODEBOOKS, 1),
                'attention_mask': np.ones((1, prompt_len + step + 1), dtype=np.int64),
                'encoder_attention_mask': enc_mask,
                'cache_position': np.array([prompt_len + step], dtype=np.int64),
            })
            outputs = self.decoder_with_past.run(['logits'] + self._past_present, feed)
            logits = outputs[0][:, -1, :]
            past = dict(zip(self._past_present, outputs[1:]))
        return np.stack(columns, axis=1)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """DAC codes [9, frames] to float32 samples at 44.1 kHz."""
        if codes.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)
        audio = self.dac.run(None, {self._dac_input: codes[None, :, :].astype(np.int64)})[0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def synthesize(self, description: str, text: str, **kwargs) -> np.ndarray:
        return self.decode(undelay(self.generate_codes(description, text, **kwargs)))
