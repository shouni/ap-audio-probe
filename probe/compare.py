"""Compare a take before and after mastering, band by band and section by section.

    python -m probe.compare audio/foo.source.wav audio/foo.wav recipes/foo.json [--alignment alignments/foo.json]

The generator keeps the untouched take beside the master for songs published from a Suno take (source.wav
and master.wav in the job directory). With both in hand, what the mastering did no longer has to be worked
back from the processed audio (spectrum's "GR" column): it is the difference.

Mastering also moves the whole song onto its loudness target, so every band changes by that gain. The table
shows each band's change relative to the whole song's change: 0 means "moved with the song", a negative value
means the band was turned down against the rest. The crest factor (peak minus RMS) shows what the limiter took.

It is the tool for trying a mastering change: process source.wav by hand, compare, and listen. Both files
must be the same take at the same sample rate; a small length difference is trimmed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import suno
from .recipe import Recipe, Section
from .spectrum import CROSSOVER_HZ, PRESENCE_HZ, UPPER_MID_HZ, _band
from .vocals import dbfs

# Longest length difference accepted between the two files. A master is the same take, so more than this
# means two different files were passed.
MAX_LENGTH_DIFFERENCE_SECONDS = 1.0

BANDS: dict[str, tuple[float | None, float | None]] = {
    "<2k": (None, UPPER_MID_HZ[0]),
    "2-5k": UPPER_MID_HZ,
    "4-6k": (PRESENCE_HZ, CROSSOVER_HZ[0]),
    "6-10k": CROSSOVER_HZ,
    ">10k": (CROSSOVER_HZ[1], None),
}


@dataclass
class SectionChange:
    section: Section
    # whole-signal level change in this section, relative to the song's change (dB)
    level: float
    # per band (keys of BANDS), relative to the song's change (dB)
    bands: dict[str, float]


@dataclass
class Comparison:
    # how much the whole song moved (dB), and the crest factor before and after
    song_gain_db: float
    crest_before_db: float
    crest_after_db: float
    # the whole song per band, relative to the song's change
    bands: dict[str, float]
    sections: list[SectionChange]


def _mono(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def _crest(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return (20.0 * np.log10(peak) if peak > 0 else 0.0) - dbfs(x)


def analyse(before_path: Path, after_path: Path, recipe: Recipe) -> Comparison:
    before, sr = _mono(before_path)
    after, after_sr = _mono(after_path)
    if after_sr != sr:
        raise ValueError(f"sample rates differ: {sr} / {after_sr}")
    if abs(len(before) - len(after)) > MAX_LENGTH_DIFFERENCE_SECONDS * sr:
        raise ValueError(
            f"lengths differ by {abs(len(before) - len(after)) / sr:.1f} s; these are not the same take"
        )
    length = min(len(before), len(after))
    before, after = before[:length], after[:length]
    seconds = length / sr

    song_gain = dbfs(after) - dbfs(before)
    split = {name: (_band(before, sr, lo, hi), _band(after, sr, lo, hi)) for name, (lo, hi) in BANDS.items()}

    def change(lo: int, hi: int) -> tuple[float, dict[str, float]]:
        level = dbfs(after[lo:hi]) - dbfs(before[lo:hi]) - song_gain
        return level, {name: dbfs(a[lo:hi]) - dbfs(b[lo:hi]) - song_gain for name, (b, a) in split.items()}

    sections = []
    for section in recipe.sections:
        lo, hi = int(section.start * sr), int(min(section.end, seconds) * sr)
        if hi - lo <= 0:
            continue
        level, bands = change(lo, hi)
        sections.append(SectionChange(section=section, level=level, bands=bands))

    return Comparison(
        song_gain_db=song_gain,
        crest_before_db=_crest(before),
        crest_after_db=_crest(after),
        bands=change(0, length)[1],
        sections=sections,
    )


def render(title: str, c: Comparison) -> str:
    names = list(BANDS)
    rule = "-" * (12 + 9 + 9 * len(names))
    lines = [
        title,
        f"song gain {c.song_gain_db:+.1f}dB   crest {c.crest_before_db:.1f} → {c.crest_after_db:.1f}dB "
        f"({c.crest_after_db - c.crest_before_db:+.1f})",
        "",
        f"{'section':<12}{'level':>9}" + "".join(f"{n:>9}" for n in names),
        rule,
    ]
    for s in c.sections:
        lines.append(
            f"{s.section.name:<12}{s.level:>+7.1f}dB" + "".join(f"{s.bands[n]:>+7.1f}dB" for n in names)
        )
    lines += [
        rule,
        f"{'whole song':<12}{0.0:>+7.1f}dB" + "".join(f"{c.bands[n]:>+7.1f}dB" for n in names),
        "Changes are relative to the song gain: 0 moved with the song, negative was turned down against it.",
        "2-5k overlaps <2k / 4-6k on purpose (where a distorted bass and the voice collide).",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="probe.compare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", type=Path, help="the untouched take (source.wav)")
    parser.add_argument("after", type=Path, help="the processed take (master.wav, or a trial)")
    parser.add_argument("recipe", type=Path, help="recipe.json")
    parser.add_argument("--alignment", type=Path,
                        help="saved Suno lyric alignment that retimes the sections "
                             "(default: alignments/<name of the processed audio>.json when it exists)")
    args = parser.parse_args()

    alignment = suno.find_alignment(args.after, args.alignment)
    recipe = suno.load_recipe(args.after, args.recipe, alignment)
    print(render(f"{recipe.title}  ({args.before.name} → {args.after.name})",
                 analyse(args.before, args.after, recipe)))
    if note := suno.timing_note(recipe, alignment):
        print(note)


if __name__ == "__main__":
    main()
