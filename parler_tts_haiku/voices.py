"""The Haiku build's voices: Indic Parler-TTS's named speakers.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Indic Parler-TTS was trained on 69 named speakers (its model card's table,
ai4bharat/indic-parler-tts); naming one in the description keeps the voice
the same from line to line. Each language has its own speakers, two of them
recommended. Konkani, Maithili, Santali, Sindhi and Urdu are supported
without named speakers: they get a described female and male voice.

A voice id is `indic-<name>` (or `indic-<language>-female|male`); the
description is DESCRIPTION with the speaker put in, unless the request or
the add-on's settings give one.
"""

from __future__ import annotations

# language tag -> (name, all speakers, recommended)
SPEAKERS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    'as': ('Assamese', ('Amit', 'Sita', 'Poonam', 'Rakesh'), ('Amit', 'Sita')),
    'bn': ('Bengali', ('Arjun', 'Aditi', 'Tapan', 'Rashmi', 'Arnav', 'Riya'), ('Arjun', 'Aditi')),
    'brx': ('Bodo', ('Bikram', 'Maya', 'Kalpana'), ('Bikram', 'Maya')),
    'hne': ('Chhattisgarhi', ('Bhanu', 'Champa'), ('Bhanu', 'Champa')),
    'doi': ('Dogri', ('Karan',), ('Karan',)),
    'en': ('English', ('Thoma', 'Mary', 'Swapna', 'Dinesh', 'Meera', 'Jatin', 'Aakash', 'Sneha',
                       'Kabir', 'Tisha', 'Chingkhei', 'Thoiba', 'Priya', 'Tarun', 'Gauri', 'Nisha',
                       'Raghav', 'Kavya', 'Ravi', 'Vikas', 'Riya'), ('Thoma', 'Mary')),
    'gu': ('Gujarati', ('Yash', 'Neha'), ('Yash', 'Neha')),
    'hi': ('Hindi', ('Rohit', 'Divya', 'Aman', 'Rani'), ('Rohit', 'Divya')),
    'kn': ('Kannada', ('Suresh', 'Anu', 'Chetan', 'Vidya'), ('Suresh', 'Anu')),
    'ml': ('Malayalam', ('Anjali', 'Anju', 'Harish'), ('Anjali', 'Harish')),
    'mni': ('Manipuri', ('Laishram', 'Ranjit'), ('Laishram', 'Ranjit')),
    'mr': ('Marathi', ('Sanjay', 'Sunita', 'Nikhil', 'Radha', 'Varun', 'Isha'), ('Sanjay', 'Sunita')),
    'ne': ('Nepali', ('Amrita',), ('Amrita',)),
    'or': ('Odia', ('Manas', 'Debjani'), ('Manas', 'Debjani')),
    'pa': ('Punjabi', ('Divjot', 'Gurpreet'), ('Divjot', 'Gurpreet')),
    'sa': ('Sanskrit', ('Aryan',), ('Aryan',)),
    'ta': ('Tamil', ('Kavitha', 'Jaya'), ('Jaya',)),
    'te': ('Telugu', ('Prakash', 'Lalitha', 'Kiran'), ('Prakash', 'Lalitha')),
}

# Supported, no named speakers.
UNNAMED: dict[str, str] = {
    'kok': 'Konkani', 'mai': 'Maithili', 'sat': 'Santali', 'sd': 'Sindhi', 'ur': 'Urdu',
}

# From each speaker's median pitch over two lines (2026-12-10; under ~165 Hz
# male), the name deciding where the two lines disagreed. Kiran's lines and
# name are both ambiguous, so Kiran is shown without one.
GENDER: dict[str, str] = {
    'Sita': 'female', 'Poonam': 'female', 'Aditi': 'female', 'Rashmi': 'female', 'Riya': 'female',
    'Maya': 'female', 'Kalpana': 'female', 'Champa': 'female', 'Mary': 'female', 'Swapna': 'female',
    'Meera': 'female', 'Sneha': 'female', 'Tisha': 'female', 'Thoiba': 'female', 'Priya': 'female',
    'Gauri': 'female', 'Nisha': 'female', 'Kavya': 'female', 'Neha': 'female', 'Divya': 'female',
    'Rani': 'female', 'Anu': 'female', 'Vidya': 'female', 'Anjali': 'female', 'Anju': 'female',
    'Laishram': 'female', 'Sunita': 'female', 'Radha': 'female', 'Isha': 'female', 'Amrita': 'female',
    'Debjani': 'female', 'Divjot': 'female', 'Kavitha': 'female', 'Jaya': 'female', 'Lalitha': 'female',
    'Amit': 'male', 'Rakesh': 'male', 'Arjun': 'male', 'Tapan': 'male', 'Arnav': 'male',
    'Bikram': 'male', 'Bhanu': 'male', 'Karan': 'male', 'Thoma': 'male', 'Dinesh': 'male',
    'Jatin': 'male', 'Aakash': 'male', 'Kabir': 'male', 'Chingkhei': 'male', 'Tarun': 'male',
    'Raghav': 'male', 'Ravi': 'male', 'Vikas': 'male', 'Yash': 'male', 'Rohit': 'male',
    'Aman': 'male', 'Suresh': 'male', 'Chetan': 'male', 'Harish': 'male', 'Ranjit': 'male',
    'Sanjay': 'male', 'Nikhil': 'male', 'Varun': 'male', 'Manas': 'male', 'Gurpreet': 'male',
    'Aryan': 'male', 'Prakash': 'male',
}

DESCRIPTION = ('{speaker} speaks at a moderate pace with a clear, close-sounding recording '
               'and no background noise.')
UNNAMED_SPEAKER = {'female': 'A female speaker', 'male': 'A male speaker'}


def voice_id(name: str) -> str:
    return 'indic-' + name.lower()


def voices() -> list[dict]:
    """The manifest's `voices`, recommended speakers first in each language."""
    out: list[dict] = []
    seen: set[str] = set()
    for tag, (language, names, recommended) in SPEAKERS.items():
        ordered = list(recommended) + [n for n in names if n not in recommended]
        for name in ordered:
            vid = voice_id(name)
            if vid in seen:     # Riya is both a Bengali and an English speaker
                vid = f'{vid}-{tag}'
            seen.add(vid)
            label = name
            if name in GENDER:
                label += f', {GENDER[name]}'
            label += f' ({language}{", recommended" if name in recommended else ""})'
            out.append({'id': vid, 'language': tag, 'display_name': label})
    for tag, language in UNNAMED.items():
        for gender in ('female', 'male'):
            out.append({'id': f'indic-{tag}-{gender}', 'language': tag,
                        'display_name': f'{gender.capitalize()} ({language})'})
    return out


def languages() -> list[str]:
    return list(SPEAKERS) + list(UNNAMED)


def speaker_for(voice: str) -> str | None:
    """The speaker phrase a voice id puts in the description, or None for an unknown id."""
    for entry in voices():
        if entry['id'] != voice:
            continue
        rest = voice[len('indic-'):]
        for gender, phrase in UNNAMED_SPEAKER.items():
            if rest.endswith('-' + gender) and rest[:-len(gender) - 1] in UNNAMED:
                return phrase
        return entry['display_name'].split(' (', 1)[0].split(',', 1)[0]
    return None


def description_for(voice: str, override: str = '') -> str | None:
    if override:
        return override
    speaker = speaker_for(voice)
    return None if speaker is None else DESCRIPTION.format(speaker=speaker)
