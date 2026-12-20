"""Обработка нот: привязка к тональности, квантование, верхняя линия."""
from __future__ import annotations

import copy

import numpy as np

from .theory import MAJOR_SCALE, MINOR_SCALE
from .transcribe import Note


def scale_pcs(tonic: int, mode: str) -> set[int]:
    return {(tonic + s) % 12 for s in (MAJOR_SCALE if mode == 'major' else MINOR_SCALE)}


def snap_to_key(notes: list[Note], tonic: int, mode: str, chord_at=None) -> list[Note]:
    """Ноты вне лада сдвигаются на ближайшую ноту лада (при равенстве — в пользу ноты текущего аккорда).

    chord_at(t) -> множество нот (0..11) аккорда в момент t или None.
    """
    sc = scale_pcs(tonic, mode)
    out = []
    for n in notes:
        n = copy.copy(n)
        n.pitch = n.raw_pitch
        n.out_of_key = n.raw_pitch % 12 not in sc
        if n.out_of_key:
            cands = [p for p in (n.raw_pitch - 1, n.raw_pitch + 1) if p % 12 in sc]
            if cands:
                tones = chord_at(n.start + 0.5 * (n.end - n.start)) if chord_at else None
                if tones and len(cands) == 2:
                    in_chord = [p for p in cands if p % 12 in tones]
                    n.pitch = in_chord[0] if len(in_chord) == 1 else min(cands)
                else:
                    n.pitch = min(cands) if len(cands) == 2 else cands[0]
        out.append(n)
    return out


def mark_out_of_key(notes: list[Note], tonic: int, mode: str) -> list[Note]:
    sc = scale_pcs(tonic, mode)
    out = []
    for n in notes:
        n = copy.copy(n)
        n.pitch = n.raw_pitch
        n.out_of_key = n.raw_pitch % 12 not in sc
        out.append(n)
    return out


def quantize(notes: list[Note], bpm: float, phase: float, grid_beats: float) -> list[Note]:
    """Привязка начала и конца нот к сетке (доля = 1/4). phase — смещение первой доли в секундах."""
    if not bpm or grid_beats <= 0:
        return notes
    step = 60.0 / bpm * grid_beats
    out = []
    for n in notes:
        n = copy.copy(n)
        s = round((n.start - phase) / step) * step + phase
        e = round((n.end - phase) / step) * step + phase
        if e <= s:
            e = s + step
        n.start, n.end = max(0.0, s), e
        out.append(n)
    return out


def top_line(notes: list[Note], min_len: float = 0.06) -> list[Note]:
    """Из полифонии оставляет только верхний голос."""
    out: list[Note] = []
    for n in sorted(notes, key=lambda x: (x.start, -x.pitch)):
        n = copy.copy(n)
        if out and n.start < out[-1].end - 0.005:
            cur = out[-1]
            if n.pitch > cur.pitch and n.start - cur.start >= min_len:
                cur.end = n.start
                out.append(n)
            elif n.pitch > cur.pitch:
                out[-1] = n
            continue
        out.append(n)
    return [n for n in out if n.end - n.start >= min_len]


def estimate_beat_phase(env: np.ndarray, fps: float, bpm: float) -> float:
    """Смещение сетки долей (сек): где в треке «падают» доли при заданном темпе."""
    if bpm is None or len(env) < fps * 4:
        return 0.0
    beat = 60.0 / bpm
    t = np.arange(len(env)) / fps
    best, best_phi = -1.0, 0.0
    for phi in np.arange(0.0, beat, 0.004):
        pts = np.arange(phi, t[-1], beat)
        v = float(np.interp(pts, t, env).sum()) / max(len(pts), 1)
        if v > best:
            best, best_phi = v, phi
    return float(best_phi)
