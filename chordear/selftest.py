"""Самопроверка собранного приложения: `ChordEar.exe --selftest` пишет результат в selftest.txt."""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np


def _synth(sr=22050, bpm=120.0):
    prog = [(0, (0, 4, 7)), (7, (7, 11, 2)), (9, (9, 0, 4)), (5, (5, 9, 0))]   # C G Am F
    beat = 60 / bpm
    cdur = 4 * beat
    n = int(sr * cdur * len(prog) * 2)
    y = np.zeros(n)
    t = np.arange(int(cdur * sr)) / sr
    truth = []
    for rep in range(2):
        for i, (root, pcs) in enumerate(prog):
            k = rep * len(prog) + i
            seg = np.zeros_like(t)
            for pc in pcs:
                f = 261.63 * 2 ** (pc / 12)
                for h in range(1, 7):
                    seg += np.sin(2 * np.pi * f * h * t) / h
            seg += 1.5 * np.sin(2 * np.pi * 65.41 * 2 ** (root / 12) * t)
            y[int(k * cdur * sr):int(k * cdur * sr) + len(t)] += seg * 0.12
            truth.append((k * cdur, (k + 1) * cdur, root, 'min' if root == 9 else 'maj'))
    rng = np.random.default_rng(1)
    for b in range(int(n / sr / beat)):
        i = int(b * beat * sr)
        m = int(0.03 * sr)
        y[i:i + m] += rng.standard_normal(m) * np.exp(-np.arange(m) / (0.008 * sr)) * (0.5 if b % 4 == 0 else 0.3)
    return (y / np.abs(y).max() * 0.8).astype(np.float32), sr, truth


def main() -> int:
    base = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.getcwd()
    lines, ok = [], True
    try:
        from .engine import analyze_audio
        y, sr, truth = _synth()
        a = analyze_audio(y[:, None], sr, level=0)
        good = tot = 0
        for k, s in enumerate(a.path):
            t = k * a.hop_sec
            tr = [x for x in truth if x[0] <= t < x[1]]
            if not tr:
                continue
            tot += 1
            good += int(s < a.vocab.K and a.vocab.roots[s] == tr[0][2] and a.vocab.is_minor(s) == (tr[0][3] == 'min'))
        acc = good / max(tot, 1)
        lines.append(f'chords acc={acc:.3f} tempo={a.tempo} key={a.key}')
        ok &= acc > 0.85 and a.tempo is not None and abs(a.tempo - 120) < 1.5
    except Exception:
        ok = False
        lines.append('analysis FAILED\n' + traceback.format_exc())
    try:
        import soundfile
        lines.append('soundfile ' + soundfile.__libsndfile_version__)
    except Exception:
        ok = False
        lines.append('soundfile FAILED\n' + traceback.format_exc())
    try:
        from . import midi, transcribe
        t = np.arange(int(2.0 * 22050)) / 22050
        tone = (0.5 * np.sin(2 * np.pi * 440 * t) * np.minimum(1.0, t * 20)).astype(np.float32)   # A4
        notes = transcribe.transcribe_stem('vocals', tone, 22050)
        good = any(n.pitch == 69 for n in notes)
        mid = os.path.join(base, 'selftest.mid')
        midi.write_midi(mid, [{'name': 'T', 'notes': notes, 'channel': 0}], 120.0, (9, 'minor'))
        good &= os.path.getsize(mid) > 30
        os.remove(mid)
        lines.append(f'onnx notes={len(notes)} ok={good}')
        ok &= good
    except Exception:
        ok = False
        lines.append('onnx/transcribe FAILED\n' + traceback.format_exc())
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        lines.append('ffmpeg ' + str(os.path.exists(exe)))
    except Exception:
        lines.append('ffmpeg missing (форматы m4a/aac работать не будут)')
    try:
        import PySide6  # noqa: F401
        lines.append('PySide6 ok')
    except Exception:
        ok = False
        lines.append('PySide6 FAILED')
    if sys.platform == 'win32':
        try:
            from . import audio_io
            lines.append(f'pyaudiowpatch available={audio_io.AUDIO_AVAILABLE}')
            ok &= audio_io.AUDIO_AVAILABLE
        except Exception:
            ok = False
            lines.append('audio_io FAILED\n' + traceback.format_exc())
    lines.append('RESULT ' + ('OK' if ok else 'FAIL'))
    try:
        with open(os.path.join(base, 'selftest.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    except Exception:
        pass
    if sys.stdout:
        print('\n'.join(lines))
    return 0 if ok else 1
