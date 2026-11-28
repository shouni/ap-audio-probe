"""Regression tests for the level step into a high point (probe.contrast), on synthesised audio."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from probe.contrast import analyse
from probe.recipe import Recipe, Section

SR = 22050


def _recipe(drop_at: float = 10.0) -> Recipe:
    return Recipe(title="Test", tempo=174, sections=[
        Section("Verse", 0.0, 6.0, ""),
        Section("Build", 6.0, drop_at, ""),
        Section("Drop", drop_at, 20.0, ""),
    ])


def _song(path, build: float, drop: float, dip_from: float | None = None, hit: float = 10.0):
    """A 60 Hz tone (the low end) plus a 1 kHz tone; amplitudes per part, optional silence before the hit."""
    t = np.arange(int(20.0 * SR)) / SR
    env = np.where(t < hit, build, drop).astype(np.float32)
    if dip_from is not None:
        env[(t >= dip_from) & (t < hit)] = 0.001
    tone = np.sin(2 * np.pi * 60.0 * t) + np.sin(2 * np.pi * 1000.0 * t)
    sf.write(path, (0.4 * env * tone).astype(np.float32), SR)
    return path


def test_a_louder_drop_reports_the_step(tmp_path):
    got = analyse(_song(tmp_path / "a.wav", build=0.5, drop=1.0), _recipe())

    assert [c.section.name for c in got] == ["Drop"]
    assert got[0].before.name == "Build"
    assert got[0].step_db == pytest.approx(6.0, abs=0.3)
    assert got[0].low_step_db == pytest.approx(6.0, abs=0.5)
    assert got[0].dip_db == pytest.approx(0.0, abs=0.5)


def test_a_build_as_loud_as_the_drop_reports_no_step(tmp_path):
    """The complaint this measures: the build stays dense up to the hit."""
    got = analyse(_song(tmp_path / "a.wav", build=1.0, drop=1.0), _recipe())

    assert got[0].step_db == pytest.approx(0.0, abs=0.3)


def test_a_pull_back_before_the_hit_shows_as_a_dip(tmp_path):
    got = analyse(_song(tmp_path / "a.wav", build=1.0, drop=1.0, dip_from=9.0), _recipe())

    assert got[0].dip_db < -20.0


def test_the_hit_is_found_near_a_boundary_taken_from_the_first_sung_line(tmp_path):
    """The vocal enters 1 s after the drop lands; the boundary says 11 s, the hit is at 10 s."""
    got = analyse(_song(tmp_path / "a.wav", build=0.25, drop=1.0), _recipe(drop_at=11.0))

    assert got[0].offset == pytest.approx(-1.0, abs=0.15)
    assert got[0].step_db == pytest.approx(12.0, abs=0.5)
