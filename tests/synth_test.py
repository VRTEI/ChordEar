"""Проверка точности на синтетических «песнях» (аккорды + бас + мелодия + ударные).

    python -m tests.synth_test           # полный прогон (~1–2 мин)
    python -m tests.synth_test --quick   # быстрый, для CI

Это проверка алгоритма, а не замена испытаний на реальной музыке.
"""
from __future__ import annotations

import sys

import numpy as np

from chordear.dsp import Decimator
from chordear.engine import LiveAnalyzer, analyze_audio
from chordear.theory import QUALITIES

from .synth import PROGS, SR, TONICS, render


def triad_ok(v, s, r, q):
    return s < v.K and v.roots[s] == r and v.is_minor(s) == (q in ('min', 'm7'))


def exact_ok(v, s, r, q):
    return s < v.K and v.roots[s] == r and QUALITIES[v.qidx[s]][0] == q


def key_score(got, true):
    """Шкала MIREX: 1 — верно, 0.5 — параллельная, 0.2 — квинта, иначе 0."""
    (t, m), (tt, tm) = got, true
    if (t, m) == (tt, tm):
        return 1.0
    if m != tm:
        rel = (tt + 9) % 12 if tm == 'major' else (tt + 3) % 12
        if t == rel:
            return 0.5
    if m == tm and (t - tt) % 12 in (5, 7):
        return 0.2
    return 0.0


def truth_at(truth, t):
    for x in truth:
        if x[0] <= t < x[1]:
            return x[2], x[3]
    return None


def main(quick: bool = False) -> int:
    names = list(PROGS)
    if quick:
        names = [names[0], names[1], names[6]]
    # (тембр, темп, громкость мелодии поверх аккордов)
    settings = ([('piano', 100.0, 0.35), ('pad', 128.0, 0.35), ('piano', 87.5, 0.9)] if not quick
                else [('piano', 110.0, 0.35), ('pad', 125.0, 0.35), ('piano', 100.0, 0.9)])
    off_tri, off_ex, live_tri, live_ex, tempo_err, keys = [], [], [], [], [], []
    for name in names:
        tonic, mode = TONICS[name]
        for i, (timbre, bpm, mel) in enumerate(settings):
            y, truth = render(PROGS[name], tonic, mode, bpm, timbre=timbre, cycles=3, seed=i + 11, melody_amp=mel)
            a = analyze_audio(y[:, None], SR, level=0)
            v = a.vocab
            ok_t = ok_e = n = 0
            for k, s in enumerate(a.path):
                tr = truth_at(truth, k * a.hop_sec)
                if tr:
                    n += 1
                    ok_t += triad_ok(v, s, *tr)
                    ok_e += exact_ok(v, s, *tr)
            off_tri.append(ok_t / n)
            off_ex.append(ok_e / n)
            tempo_err.append(abs(a.tempo - bpm) if a.tempo else 99)
            keys.append(key_score(a.key[:2], (tonic, mode)))
            dec = Decimator(44100)
            la = LiveAnalyzer(dec.sr, level=0, lag=4)
            for j in range(0, len(y), 1024):
                la.feed(dec.process(y[j:j + 1024]))
            ok_t = ok_e = n = 0
            for t0, t1, s in la.segs:
                for tt in np.arange(max(t0, 8.0), t1, 0.05):
                    tr = truth_at(truth, tt)
                    if tr:
                        n += 1
                        ok_t += triad_ok(la.vocab, s, *tr)
                        ok_e += exact_ok(la.vocab, s, *tr)
            live_tri.append(ok_t / max(n, 1))
            live_ex.append(ok_e / max(n, 1))
            print(f'{name:28s} {timbre:5s} {bpm:6.1f} bpm мелодия {mel:.2f} | файл: {off_tri[-1]:.3f}  живой: {live_tri[-1]:.3f} | '
                  f'темп {a.tempo:.2f} | тональность {key_score(a.key[:2], (tonic, mode)):.1f}')
    print()
    print(f'Файл   — основные аккорды: {np.mean(off_tri):.3f}')
    print(f'Живой  — основные аккорды: {np.mean(live_tri):.3f}')
    print(f'Темп   — средняя ошибка {np.mean(tempo_err):.3f} BPM, максимум {np.max(tempo_err):.3f}')
    print(f'Тональность (шкала MIREX): {np.mean(keys):.2f}')
    ok = np.mean(off_tri) > 0.9 and np.mean(live_tri) > 0.85 and np.max(tempo_err) < 1.0
    print('РЕЗУЛЬТАТ:', 'OK' if ok else 'ПРОВАЛ')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main('--quick' in sys.argv))
