"""Regression tests for retiming a recipe's sections onto a Suno take (probe.suno).

The alignments are made up in the shape Suno returns: a newline opens a line, a blank line separates blocks.
"""

from __future__ import annotations

import json

import pytest

from probe import recipe as recipe_mod
from probe.suno import lines_of, load_words, retime, timing_note


def _word(text: str, start: float, end: float) -> dict:
    return {"word": text, "start_s": start, "end_s": end, "success": True}


def _recipe(tmp_path, lyrics: str, target: str = "suno"):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({
        "title": "Test", "tempo": 174, "audio_target": target, "compose_mode": "liquid_dnb",
        "sections": [
            {"name": "Intro", "start_seconds": 0, "end_seconds": 44, "prompt": "extended intro"},
            {"name": "Verse", "start_seconds": 44, "end_seconds": 66, "prompt": "light breaks"},
            {"name": "Build", "start_seconds": 66, "end_seconds": 77, "prompt": "snare roll"},
            {"name": "Drop", "start_seconds": 77, "end_seconds": 121, "prompt": "full breaks"},
            {"name": "Outro", "start_seconds": 121, "end_seconds": 165, "prompt": "extended outro"},
        ],
        "lyrics": {"lyrics": lyrics},
    }), encoding="utf-8")
    return recipe_mod.load(path)


LYRICS = "[Verse]\none two\nthree four\n[Build]\nfive\n[Drop]\nsix\nseven"

# Verse 20-30 s, Build 31-35 s, Drop 40-52 s; nothing like the recipe's 44 / 66 / 77
WORDS = [
    _word("one", 20.0, 21.0), _word(" two", 21.0, 22.0),
    _word("\nthree", 25.0, 26.0), _word(" four", 26.0, 30.0),
    _word("\n\nfive", 31.0, 35.0),
    _word("\n\nsix", 40.0, 42.0),
    _word("\nseven", 50.0, 52.0), _word("\n\n", 52.0, 52.5),
]


def _spans(recipe):
    return {s.name: (s.start, s.end) for s in recipe.sections}


def test_suno_recipe_marks_sections_without_lyrics_as_instrumental(tmp_path):
    """A Suno recipe has no "Instruments only" marker; the lyrics are the only evidence."""
    rec = _recipe(tmp_path, LYRICS)

    assert [s.name for s in rec.sections if s.instrumental] == ["Intro", "Outro"]


def test_lyria_recipe_keeps_the_marker_rule(tmp_path):
    rec = _recipe(tmp_path, LYRICS, target="lyria")

    assert not any(s.instrumental for s in rec.sections)


def test_drop_counts_as_the_high_point(tmp_path):
    rec = _recipe(tmp_path, LYRICS)

    assert {s.name: s.role for s in rec.sections} == {
        "Intro": "other", "Verse": "verse", "Build": "build", "Drop": "peak", "Outro": "other",
    }


def test_sections_move_onto_the_sung_lines(tmp_path):
    rec = retime(_recipe(tmp_path, LYRICS), WORDS, audio_seconds=100.0)

    assert _spans(rec) == {
        "Intro": (0.0, 20.0),
        "Verse": (20.0, 31.0),
        "Build": (31.0, 40.0),
        # an instrumental section follows, so the Drop ends at its last sung word
        "Drop": (40.0, 52.5),
        "Outro": (52.5, 100.0),
    }


def test_blocks_are_used_when_the_line_counts_do_not_fit(tmp_path):
    """One Verse line missing from the alignment: counts fail, but the three blocks still name the sections."""
    words = [w for w in WORDS if "three" not in w["word"] and "four" not in w["word"]]

    rec = retime(_recipe(tmp_path, LYRICS), words, audio_seconds=100.0)

    assert _spans(rec)["Verse"] == (20.0, 31.0)
    assert _spans(rec)["Drop"][0] == 40.0


def test_refuses_to_guess_when_neither_lines_nor_blocks_fit(tmp_path):
    words = [_word("one", 20.0, 21.0), _word("\ntwo", 22.0, 23.0)]

    with pytest.raises(ValueError, match="cannot be retimed"):
        retime(_recipe(tmp_path, LYRICS), words)


def test_a_stray_first_piece_does_not_move_the_line_start():
    """Seen on a real take: the first letter of the first word placed 17 s early, inside the intro."""
    words = [_word("C", 7.4, 8.3), _word("old", 24.8, 25.1), _word(" steel", 25.1, 25.5)]

    assert lines_of(words)[0].start == 24.8


def test_load_words_accepts_the_response_or_the_bare_array(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"status": "complete", "words": WORDS}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps(WORDS), encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps({"status": "processing", "words": []}), encoding="utf-8")

    assert load_words(tmp_path / "a.json") == load_words(tmp_path / "b.json") == WORDS
    with pytest.raises(ValueError, match="no words"):
        load_words(tmp_path / "c.json")


def test_a_suno_recipe_without_an_alignment_is_flagged(tmp_path):
    rec = _recipe(tmp_path, LYRICS)

    assert "unreliable" in timing_note(rec, None)
    assert timing_note(_recipe(tmp_path, LYRICS, target="lyria"), None) is None
