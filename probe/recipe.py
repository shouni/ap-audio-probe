"""Read the section layout from a recipe JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# A section marked instrumental always starts its prompt with this phrase (the generator's prompt convention).
INSTRUMENTAL_MARKER = "Instruments only"


# Section names that carry a song's high point. Pop layouts call it Chorus; drum and bass layouts call it Drop
# (sung there, unlike an EDM drop). Summaries that compare "the loud part" with the verse use this instead of
# the literal word Chorus, which left every drum and bass song without a value.
PEAK_WORDS = ("Chorus", "Drop")
# Sections that lead into a high point.
BUILD_WORDS = ("Build", "Pre-Chorus")


@dataclass(frozen=True)
class Section:
    name: str
    start: float
    end: float
    prompt: str
    # no_lyrics is set for a recipe written for Suno when the section has no lyric lines. Such recipes do not
    # carry INSTRUMENTAL_MARKER (a Lyria prompt convention), so the lyrics are the only evidence there.
    no_lyrics: bool = False

    @property
    def instrumental(self) -> bool:
        """Whether the recipe itself says this section is instruments only."""
        return self.no_lyrics or INSTRUMENTAL_MARKER in self.prompt

    @property
    def role(self) -> str:
        """peak (Chorus / Drop), build, verse or other, from the section name."""
        if any(w in self.name for w in PEAK_WORDS):
            return "peak"
        if any(w in self.name for w in BUILD_WORDS):
            return "build"
        return "verse" if "Verse" in self.name else "other"


@dataclass(frozen=True)
class Recipe:
    title: str
    tempo: int
    sections: list[Section]
    # lyrics maps a section name to the lines that should be sung there. Empty for instrumentals.
    lyrics: dict[str, list[str]] = field(default_factory=dict)
    # compose_mode is the generator's composing mode (edm_pop, sparkle_rock, ...). Cross-song comparisons
    # use it to line up songs of the same mode. Older recipes lack it, and then it is empty.
    compose_mode: str = ""
    # audio_target is the model the recipe was designed for ("lyria" / "suno"; empty in older recipes). Suno
    # does not keep the section seconds, so a suno recipe needs its sections retimed (probe.suno) before any
    # per-section measurement means anything.
    audio_target: str = ""

    @property
    def declared_duration(self) -> float:
        return max(s.end for s in self.sections) if self.sections else 0.0


def parse_lyrics(text: str) -> dict[str, list[str]]:
    """Split lyrics separated by tag lines such as `[Verse]` into lines per section name.

    Tags are assumed to match sections[].name exactly (the generator's convention).
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)
    return sections


def load(path: Path) -> Recipe:
    data = json.loads(path.read_text(encoding="utf-8"))
    lyrics = parse_lyrics((data.get("lyrics") or {}).get("lyrics", ""))
    audio_target = data.get("audio_target", "")
    sections = [
        Section(
            name=s["name"],
            start=float(s["start_seconds"]),
            end=float(s["end_seconds"]),
            prompt=s["prompt"],
            no_lyrics=audio_target == "suno" and not lyrics.get(s["name"]),
        )
        for s in data["sections"]
    ]
    sections.sort(key=lambda s: s.start)

    return Recipe(
        title=data["title"],
        tempo=int(data["tempo"]),
        sections=sections,
        lyrics=lyrics,
        compose_mode=data.get("compose_mode", ""),
        audio_target=audio_target,
    )
