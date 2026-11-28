"""Measure how hard each high point lands: the level step from the section before it into a Chorus or Drop.

    python -m probe.contrast audio/foo.wav recipes/foo.json [--alignment alignments/foo.json]

A drop that "does not explode" is a small step: the build before it is already as loud and as full in the
low end as the drop itself. On 2026-11-28 a listening model said so about dancefloor drum and bass takes
("the build stays dense right up to the hit"), and nothing here put a number on it. Three values per high
point:

- step: whole-signal level, first AFTER_SECONDS of the section minus the last BEFORE_SECONDS before it.
- low step: the same in 40-120Hz, where the kick and sub return on a drop.
- dip: how far the level falls, at its lowest, in the last DIP_SECONDS before the hit, relative to the
  section before. A build that pulls back just before the drop shows a negative dip.

Section boundaries decide everything here. For a Suno take, pass the lyric alignment; the boundary is then the
first sung line, which can sit a beat or a bar away from the hit, so the hit is searched within
SEARCH_SECONDS of the boundary (where the low step is largest) and the offset found is reported.
There is no pass line: use it to compare takes of one recipe, and before / after a prompt change.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import suno
from .recipe import Recipe, Section
from .spectrum import LOW_PUNCH_HZ, _band
from .vocals import dbfs

# About 2.9 and 5.8 bars at 174 BPM: long enough to average over a drum pattern, short enough to stay inside
# a build of 8 bars.
BEFORE_SECONDS = 4.0
AFTER_SECONDS = 8.0
# The last two bars or so before the hit, where a build drops the drums or the bass.
DIP_SECONDS = 2.0
DIP_WINDOW_SECONDS = 0.4
# How far from the boundary the hit is searched, and the search grid.
SEARCH_SECONDS = 2.0
SEARCH_STEP_SECONDS = 0.1


@dataclass
class Contrast:
    section: Section
    before: Section
    # seconds from the section boundary to where the hit was found
    offset: float
    step_db: float
    low_step_db: float
    dip_db: float


def _level(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    return dbfs(x[max(int(lo * sr), 0) : max(int(hi * sr), 0)])


def analyse(audio_path: Path, recipe: Recipe) -> list[Contrast]:
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    seconds = len(mono) / sr
    low = _band(mono, sr, *LOW_PUNCH_HZ)

    results = []
    for before, section in zip(recipe.sections, recipe.sections[1:], strict=False):
        if section.role != "peak" or section.start >= seconds:
            continue
        after = min(AFTER_SECONDS, section.end - section.start, seconds - section.start)
        lead = min(BEFORE_SECONDS, before.end - before.start)
        if after <= 0 or lead <= 0:
            continue

        def low_step(at: float, lead=lead, after=after) -> float:
            return _level(low, sr, at, at + after) - _level(low, sr, at - lead, at)

        offsets = np.arange(-SEARCH_SECONDS, SEARCH_SECONDS + 1e-9, SEARCH_STEP_SECONDS)
        offsets = [o for o in offsets if section.start + o - lead >= 0 and section.start + o + after <= seconds]
        offset = float(max(offsets, key=lambda o: low_step(section.start + o))) if offsets else 0.0
        hit = section.start + offset

        body = _level(mono, sr, hit - lead, hit)
        windows = np.arange(hit - min(DIP_SECONDS, lead), hit - DIP_WINDOW_SECONDS + 1e-9, DIP_WINDOW_SECONDS / 2)
        lowest = min((_level(mono, sr, w, w + DIP_WINDOW_SECONDS) for w in windows), default=body)
        results.append(
            Contrast(
                section=section,
                before=before,
                offset=offset,
                step_db=_level(mono, sr, hit, hit + after) - body,
                low_step_db=low_step(hit),
                dip_db=lowest - body,
            )
        )
    return results


def render(title: str, contrasts: list[Contrast]) -> str:
    lines = [
        title,
        "",
        f"{'into':<12} {'from':<12} {'hit':>8} {'offset':>8} {'step':>8} {'low step':>9} {'dip':>8}",
        "-" * 72,
    ]
    for c in contrasts:
        lines.append(
            f"{c.section.name:<12} {c.before.name:<12} {c.section.start + c.offset:>7.1f}s {c.offset:>+7.1f}s "
            f"{c.step_db:>+6.1f}dB {c.low_step_db:>+7.1f}dB {c.dip_db:>+6.1f}dB"
        )
    lines += [
        "-" * 72,
        f"step: level of the first {AFTER_SECONDS:.0f} s minus the {BEFORE_SECONDS:.0f} s before the hit. "
        "low step: the same in 40-120Hz.",
        f"dip: lowest {DIP_WINDOW_SECONDS:.1f} s in the last {DIP_SECONDS:.0f} s before the hit, "
        "relative to the section before. Near 0 means the build never pulls back.",
    ]
    if not contrasts:
        lines.insert(4, "(no Chorus or Drop section with a section before it)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="probe.contrast", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path, help="audio (master.wav recommended)")
    parser.add_argument("recipe", type=Path, help="recipe.json")
    parser.add_argument("--alignment", type=Path,
                        help="saved Suno lyric alignment that retimes the sections "
                             "(default: alignments/<audio name>.json when it exists)")
    args = parser.parse_args()

    alignment = suno.find_alignment(args.audio, args.alignment)
    recipe = suno.load_recipe(args.audio, args.recipe, alignment)
    print(render(f"{recipe.title}  ({args.audio.stem})", analyse(args.audio, recipe)))
    if note := suno.timing_note(recipe, alignment):
        print(note)


if __name__ == "__main__":
    main()
