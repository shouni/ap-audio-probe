"""Move a recipe's section boundaries onto where a Suno take actually sings them.

A recipe written for Suno carries section seconds, but only their total reaches Suno: each section's length
follows the amount of lyrics, and takes add breaks nobody asked for. Measured against the recipe's seconds,
every per-section number (voice, bands, balance) lands on the wrong part of the song. Suno's lyric alignment
(audio-lyrics-alignment) says when each word was sung, so the boundaries are taken from it.

The alignment is only available through Suno's API, so the caller saves the response (or its words array) to
alignments/<audio name>.json. The same file serves subtitle tools that read Suno word timings.

What the alignment looks like (2026-11-28, v6 takes): no section tags, a newline at the start of the word
that opens a line, and a blank line (two newlines) where the sent lyrics had one between sections. A recipe
does not always put blank lines between sections, so lines are assigned to sections by the recipe's line
counts first, and by blank-line blocks only when the counts do not fit.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import soundfile as sf

from . import recipe as recipe_mod
from .recipe import Recipe, Section

_TAG = re.compile(r"\[[^\]]*\]")

# A line's first word piece is sometimes placed far too early: on one take the "C" of "Cold" sat at 7.4 s
# and the rest of the word at 24.8 s, inside a 25 s intro. A leading piece this short, followed by a gap this
# long, is dropped when the line's start is taken.
STRAY_PIECE_SECONDS = 1.5
STRAY_GAP_SECONDS = 3.0


@dataclass(frozen=True)
class Line:
    start: float
    end: float
    # block counts the blank-line separated groups in the alignment, from 0
    block: int


def load_words(path: Path) -> list[dict]:
    """Take the words out of a saved Suno alignment (the response as is, or the words array)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words = data.get("words") if isinstance(data, dict) else data
    if not isinstance(words, list) or not words:
        raise ValueError(f"{path}: no words found (is the alignment still processing?)")
    return words


def lines_of(words: list[dict]) -> list[Line]:
    """Group Suno's words into sung lines.

    A word whose text has something after a newline opens a new line; a word that only ends with newlines
    (the last word of the song) still belongs to the line before.
    """
    groups: list[list[tuple[float, float]]] = []
    blocks: list[int] = []
    block = 0
    for w in words:
        text = _TAG.sub("", w["word"])
        span = (float(w["start_s"]), float(w["end_s"]))
        head, _, tail = text.rpartition("\n")
        opens = "\n" in text and bool(tail.strip())
        if opens and groups:
            if "\n\n" in head + "\n":
                block += 1
            groups.append([span])
            blocks.append(block)
        elif groups:
            groups[-1].append(span)
        else:
            groups.append([span])
            blocks.append(block)

    lines = []
    for pieces, b in zip(groups, blocks, strict=True):
        while (
            len(pieces) > 1
            and pieces[0][1] - pieces[0][0] <= STRAY_PIECE_SECONDS
            and pieces[1][0] - pieces[0][1] >= STRAY_GAP_SECONDS
        ):
            pieces = pieces[1:]
        lines.append(Line(start=pieces[0][0], end=max(e for _, e in pieces), block=b))
    return lines


def _sung_spans(recipe: Recipe, lines: list[Line]) -> dict[str, tuple[float, float]]:
    """Return (first line start, last line end) per sung section name."""
    sung = [s for s in recipe.sections if recipe.lyrics.get(s.name)]
    counts = [len(recipe.lyrics[s.name]) for s in sung]

    if sum(counts) == len(lines):
        groups, at = [], 0
        for n in counts:
            groups.append(lines[at : at + n])
            at += n
    else:
        blocks = sorted({ln.block for ln in lines})
        if len(blocks) != len(sung):
            raise ValueError(
                f"the alignment has {len(lines)} lines in {len(blocks)} blocks, the recipe {sum(counts)} lines "
                f"in {len(sung)} sung sections; a take that dropped or repeated lines cannot be retimed "
                "without guessing"
            )
        groups = [[ln for ln in lines if ln.block == b] for b in blocks]
    return {s.name: (g[0].start, max(ln.end for ln in g)) for s, g in zip(sung, groups, strict=True)}


def retime(recipe: Recipe, words: list[dict], audio_seconds: float | None = None) -> Recipe:
    """Return the recipe with its sections moved onto the take.

    A sung section starts at its first line. It ends where the next sung section starts, or at its own last
    line when an instrumental section follows. Instrumental sections fill what is left between their sung
    neighbours (several in a row share it in proportion to their recipe lengths). The song ends at
    audio_seconds, or at the later of the recipe's length and the last sung word when that is not given.
    """
    spans = _sung_spans(recipe, lines_of(words))
    sections = recipe.sections
    last_word = max(end for _, end in spans.values())
    total = audio_seconds if audio_seconds is not None else max(recipe.declared_duration, last_word)

    # starts[i] is where section i begins; None until an instrumental run is laid out
    starts: list[float | None] = [spans[s.name][0] if s.name in spans else None for s in sections]
    starts[0] = 0.0 if starts[0] is None else min(starts[0], 0.0)

    i = 0
    while i < len(sections):
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < len(sections) and starts[j] is None:
            j += 1
        lo = spans[sections[i - 1].name][1] if sections[i - 1].name in spans else starts[i - 1]
        hi = starts[j] if j < len(sections) else total
        hi = max(hi, lo)
        weights = [max(s.end - s.start, 0.0) for s in sections[i:j]]
        at, scale = lo, (hi - lo) / (sum(weights) or 1.0)
        for k, w in zip(range(i, j), weights, strict=True):
            starts[k] = at
            at += w * scale
        i = j

    ends = [*starts[1:], max(total, starts[-1])]
    moved = [
        Section(name=s.name, start=float(a), end=float(b), prompt=s.prompt, no_lyrics=s.no_lyrics)
        for s, a, b in zip(sections, starts, ends, strict=True)
    ]
    return replace(recipe, sections=moved)


def find_alignment(audio: Path, explicit: Path | None = None, directory: Path = Path("alignments")) -> Path | None:
    """The alignment to use for an audio file: the explicit one, else <directory>/<audio name>.json if present."""
    if explicit is not None:
        return explicit
    candidate = directory / f"{audio.stem}.json"
    return candidate if candidate.exists() else None


def load_recipe(audio: Path, recipe_path: Path, alignment: Path | None = None) -> Recipe:
    """Load a recipe for an audio file, retimed when an alignment is given."""
    rec = recipe_mod.load(recipe_path)
    if alignment is None:
        return rec
    return retime(rec, load_words(alignment), sf.info(str(audio)).duration)


def timing_note(recipe: Recipe, alignment: Path | None) -> str | None:
    """One line saying where the section times came from; None when there is nothing to say."""
    if alignment is not None:
        return f"section times: from the Suno alignment ({alignment})"
    if recipe.audio_target == "suno":
        return (
            "section times: from the recipe, which Suno does not keep. Per-section values are unreliable; "
            "save the take's lyric alignment and pass --alignment"
        )
    return None
