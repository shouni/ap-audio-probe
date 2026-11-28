"""Regression tests for the before / after mastering comparison (probe.compare), on synthesised audio."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from probe.compare import analyse
from probe.recipe import Recipe, Section

SR = 44100
SECONDS = 8.0


def _recipe() -> Recipe:
    return Recipe(title="Test", tempo=174, sections=[
        Section("Verse", 0.0, 4.0, ""),
        Section("Drop", 4.0, 8.0, ""),
    ])


def _write(path, gains: dict[float, tuple[float, float]], overall: float = 1.0):
    """Sum of sines; gains maps a frequency to its amplitude in the (Verse, Drop) halves."""
    t = np.arange(int(SECONDS * SR)) / SR
    first = t < 4.0
    x = np.zeros_like(t)
    for freq, (verse, drop) in gains.items():
        x += np.where(first, verse, drop) * np.sin(2 * np.pi * freq * t)
    sf.write(path, (overall * x).astype(np.float32), SR)
    return path


def test_a_plain_gain_change_shows_no_band_change(tmp_path):
    tones = {500.0: (0.1, 0.1), 3000.0: (0.1, 0.1), 8000.0: (0.1, 0.1)}
    before = _write(tmp_path / "b.wav", tones)
    after = _write(tmp_path / "a.wav", tones, overall=2.0)

    got = analyse(before, after, _recipe())

    assert got.song_gain_db == pytest.approx(6.0, abs=0.1)
    assert all(abs(v) < 0.2 for v in got.bands.values())
    assert all(abs(s.level) < 0.2 for s in got.sections)


def test_a_cut_in_one_band_of_one_section_is_located(tmp_path):
    """2-5 kHz halved in the Drop only: the Drop's 2-5k column shows it and the Verse's does not."""
    before = _write(tmp_path / "b.wav", {500.0: (0.2, 0.2), 3000.0: (0.1, 0.1)})
    after = _write(tmp_path / "a.wav", {500.0: (0.2, 0.2), 3000.0: (0.1, 0.05)})

    got = analyse(before, after, _recipe())
    by_name = {s.section.name: s for s in got.sections}

    drop_cut = by_name["Drop"].bands["2-5k"] - by_name["Verse"].bands["2-5k"]
    assert drop_cut == pytest.approx(-6.0, abs=0.3)
    assert by_name["Drop"].bands["<2k"] - by_name["Verse"].bands["<2k"] == pytest.approx(0.0, abs=0.2)


def test_limiting_shows_as_a_smaller_crest_factor(tmp_path):
    t = np.arange(int(SECONDS * SR)) / SR
    x = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    sf.write(tmp_path / "b.wav", x.astype(np.float32), SR)
    sf.write(tmp_path / "a.wav", np.clip(x, -0.25, 0.25).astype(np.float32), SR)

    got = analyse(tmp_path / "b.wav", tmp_path / "a.wav", _recipe())

    assert got.crest_after_db < got.crest_before_db - 1.0


def test_two_different_takes_are_refused(tmp_path):
    t = np.arange(int(4.0 * SR)) / SR
    sf.write(tmp_path / "short.wav", (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), SR)
    full = _write(tmp_path / "b.wav", {440.0: (0.1, 0.1)})

    with pytest.raises(ValueError, match="not the same take"):
        analyse(full, tmp_path / "short.wav", _recipe())
