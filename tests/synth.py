"""Синтетические «песни»: аккорды + бас + мелодия + ударные. Нужны для проверки точности."""
from __future__ import annotations

import numpy as np

SR = 44100
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
IV = {'maj': (0, 4, 7), 'min': (0, 3, 7), '7': (0, 4, 7, 10), 'maj7': (0, 4, 7, 11), 'm7': (0, 3, 7, 10)}


def midi_hz(m, cents=0.0):
    return 440.0 * 2 ** ((m - 69 + cents / 100.0) / 12)


def tone(f, dur, timbre, rng, amp=1.0, decay=1.2):
    n = int(dur * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    nh = 14 if timbre == 'pad' else 10
    for h in range(1, nh + 1):
        fh = f * h
        if fh > 9000:
            break
        if timbre == 'piano':
            fh *= 1 + 0.0003 * h * h
            a = 1.0 / h ** 1.1
            d = np.exp(-t / (decay / (1 + 0.4 * h)))
        else:
            a = 1.0 / h
            d = np.exp(-t / 6.0)
        y += a * d * np.sin(2 * np.pi * fh * t + rng.uniform(0, 6.28))
    att = np.minimum(1, t / 0.012)
    rel = np.minimum(1, (dur - t) / 0.03)
    return amp * y * att * rel


def drums(total, bpm, rng):
    out = np.zeros(int(total * SR) + SR)
    beat = 60.0 / bpm
    nb = int(total / beat)
    for b in range(nb):
        t0 = b * beat
        if b % 4 in (0, 2):  # kick
            n = int(0.15 * SR)
            tt = np.arange(n) / SR
            k = np.sin(2 * np.pi * (50 * tt + 70 * (1 - np.exp(-tt * 30)) / 30)) * np.exp(-tt / 0.05)
            i = int(t0 * SR)
            out[i:i + n] += 0.9 * k
        if b % 4 in (1, 3):  # snare
            n = int(0.12 * SR)
            nz = rng.standard_normal(n) * np.exp(-np.arange(n) / SR / 0.04)
            i = int(t0 * SR)
            out[i:i + n] += 0.45 * nz
        for e in range(2):  # хэт на восьмых
            n = int(0.04 * SR)
            nz = np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR / 0.01)
            i = int((t0 + e * beat / 2) * SR)
            out[i:i + n] += 0.12 * nz
    return out


def render(prog, tonic, mode, bpm, beats_per_chord=4, cycles=3, timbre='piano', melody=True,
           with_drums=True, cents=0.0, seed=0, restrike=True, melody_amp=0.35):
    """prog: [(степень в полутонах от тоники, качество), ...]. Возвращает (аудио, [(t0,t1,root,quality)])."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    cdur = beats_per_chord * beat
    chords = []
    for _ in range(cycles):
        for deg, q in prog:
            chords.append(((tonic + deg) % 12, q))
    total = cdur * len(chords)
    y = np.zeros(int(total * SR) + 3 * SR)
    truth = []
    scale = MAJOR if mode == 'major' else MINOR
    for i, (r, q) in enumerate(chords):
        t0 = i * cdur
        truth.append((t0, t0 + cdur, r, q))
        ivs = IV[q]
        inv = int(rng.integers(0, 2))
        notes = []
        for j, iv in enumerate(ivs):
            m = 48 + r + iv
            if j < inv:
                m += 12
            notes.append(m)
        strikes = range(beats_per_chord) if (timbre == 'piano' and restrike) else [0]
        for b in strikes:
            d = (beat + 0.25) if (timbre == 'piano' and restrike) else (cdur + 0.3)
            seg = np.zeros(int(d * SR))
            for m in notes:
                seg += tone(midi_hz(m, cents), d, timbre, rng, 0.5)
            if b % 2 == 0:  # бас
                seg += tone(midi_hz(36 + r, cents), d, 'piano', rng, 0.9, decay=2.0)
            i0 = int((t0 + b * beat) * SR)
            y[i0:i0 + len(seg)] += seg
        if melody:  # «вокал» из нот лада
            for e in range(beats_per_chord * 2):
                deg = scale[int(rng.integers(0, 7))]
                m = 64 + (tonic + deg) % 12
                d = beat / 2
                s2 = tone(midi_hz(m, cents), d, 'pad', rng, melody_amp)
                j0 = int((t0 + e * d) * SR)
                y[j0:j0 + len(s2)] += s2
    if with_drums:
        d = drums(total, bpm, rng)
        n = min(len(d), len(y))
        y[:n] += d[:n]
    y = y / (np.abs(y).max() + 1e-9) * 0.8
    return y[:int(total * SR)].astype(np.float32), truth


PROGS = {
    'C major  C-G-Am-F': ((0, 'maj'), (7, 'maj'), (9, 'min'), (5, 'maj')), 
    'A minor  Am-F-C-G': ((0, 'min'), (8, 'maj'), (3, 'maj'), (10, 'maj')),
    'D major  D-A-Bm-G': ((0, 'maj'), (7, 'maj'), (9, 'min'), (5, 'maj')),
    'E minor  Em-C-G-D': ((0, 'min'), (8, 'maj'), (3, 'maj'), (10, 'maj')),
    'Bb major Bb-F-Gm-Eb': ((0, 'maj'), (7, 'maj'), (9, 'min'), (5, 'maj')),
    'F# minor F#m-D-A-E': ((0, 'min'), (8, 'maj'), (3, 'maj'), (10, 'maj')),
    'C jazz   Dm7-G7-Cmaj7-Am7': ((2, 'm7'), (7, '7'), (0, 'maj7'), (9, 'm7')),
}
TONICS = {
    'C major  C-G-Am-F': (0, 'major'), 'A minor  Am-F-C-G': (9, 'minor'),
    'D major  D-A-Bm-G': (2, 'major'), 'E minor  Em-C-G-D': (4, 'minor'),
    'Bb major Bb-F-Gm-Eb': (10, 'major'), 'F# minor F#m-D-A-E': (6, 'minor'),
    'C jazz   Dm7-G7-Cmaj7-Am7': (0, 'major'),
}
