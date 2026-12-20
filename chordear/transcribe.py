"""Аудио -> ноты: Basic Pitch (ONNX) + разбор ударных по полосам. Работает с отдельными дорожками."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import argrelmax, resample_poly

SR = 22050
FFT_HOP = 256
WIN = 43844                      # окно модели, отсчётов
N_FR = 172                       # кадров на окно
OVERLAP = 30 * FFT_HOP
HOP = WIN - OVERLAP
N_OLAP = 15
FRAME_SEC = HOP / (N_FR - 2 * N_OLAP) / SR       # ≈ 11.55 мс
MIDI_OFFSET = 21


@dataclass
class Note:
    start: float
    end: float
    pitch: int
    velocity: int = 90
    raw_pitch: int = -1          # высота до привязки к тональности
    out_of_key: bool = False

    def __post_init__(self):
        if self.raw_pitch < 0:
            self.raw_pitch = self.pitch


def _model_path() -> str:
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(base, 'chordear', 'models', 'nmp.onnx') if hasattr(sys, '_MEIPASS') \
        else os.path.join(base, 'models', 'nmp.onnx')
    return p


_SESSION = None


def _session():
    global _SESSION
    if _SESSION is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        _SESSION = ort.InferenceSession(_model_path(), so, providers=['CPUExecutionProvider'])
    return _SESSION


def predict(audio: np.ndarray, rate: int, progress=None):
    """audio: моно float32. -> (note (T,88), onset (T,88)), кадры по FRAME_SEC."""
    if rate != SR:
        from math import gcd
        g = gcd(rate, SR)
        audio = resample_poly(audio, SR // g, rate // g)
    audio = audio.astype(np.float32)
    n_orig = len(audio)
    padded = np.concatenate([np.zeros(OVERLAP // 2, np.float32), audio])
    sess = _session()
    names = [o.name for o in sess.get_outputs()]
    iname = sess.get_inputs()[0].name
    starts = list(range(0, len(padded), HOP))
    notes, onsets = [], []
    for k, s in enumerate(starts):
        w = padded[s:s + WIN]
        if len(w) < WIN:
            w = np.pad(w, (0, WIN - len(w)))
        out = dict(zip(names, sess.run(None, {iname: w[None, :, None]})))
        # порядок выходов модели: :0 контур, :1 ноты, :2 онсеты
        onsets.append(out['StatefulPartitionedCall:2'][0][N_OLAP:-N_OLAP])
        notes.append(out['StatefulPartitionedCall:1'][0][N_OLAP:-N_OLAP])
        if progress:
            progress((k + 1) / len(starts))
    n_frames = int(np.floor(n_orig / (HOP / (N_FR - 2 * N_OLAP)))) + 1
    return np.concatenate(notes)[:n_frames], np.concatenate(onsets)[:n_frames]


def _infer_onsets(onsets, frames, n_diff=2):
    diffs = []
    for n in range(1, n_diff + 1):
        fa = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(fa[n:, :] - fa[:-n, :])
    d = np.min(diffs, axis=0)
    d[d < 0] = 0
    d[:n_diff, :] = 0
    if d.max() > 0 and onsets.max() > 0:
        d = onsets.max() * d / d.max()
    return np.maximum(onsets, d)


def extract_notes(frames, onsets, onset_thresh=0.5, frame_thresh=0.3, min_frames=9,
                  lo=21, hi=108, energy_tol=11) -> list[Note]:
    n = frames.shape[0]
    if n < 3:
        return []
    f = frames.copy()
    o = onsets.copy()
    lo_i, hi_i = max(lo - MIDI_OFFSET, 0), min(hi - MIDI_OFFSET, 87)
    f[:, :lo_i] = 0
    f[:, hi_i + 1:] = 0
    o[:, :lo_i] = 0
    o[:, hi_i + 1:] = 0
    o = _infer_onsets(o, f)
    peaks = np.zeros_like(o)
    idx = argrelmax(o, axis=0)
    peaks[idx] = o[idx]
    ti, fi = np.where(peaks >= onset_thresh)
    order = np.argsort(-ti, kind='stable')
    ti, fi = ti[order], fi[order]
    rem = f.copy()
    events = []
    for s, q in zip(ti, fi):
        if s >= n - 1:
            continue
        i, k = s + 1, 0
        while i < n - 1 and k < energy_tol:
            k = k + 1 if rem[i, q] < frame_thresh else 0
            i += 1
        i -= k
        if i - s <= min_frames:
            continue
        rem[s:i, q] = 0
        if q < 87:
            rem[s:i, q + 1] = 0
        if q > 0:
            rem[s:i, q - 1] = 0
        amp = float(np.mean(f[s:i, q]))
        events.append(Note(s * FRAME_SEC, i * FRAME_SEC, int(q + MIDI_OFFSET), int(np.clip(40 + amp * 110, 30, 127))))
    events.sort(key=lambda x: (x.start, x.pitch))
    return events


def to_monophonic(notes: list[Note], min_len=0.07) -> list[Note]:
    """Одна нота в момент времени: при перекрытии оставляем более громкую/длинную."""
    out: list[Note] = []
    for nt in sorted(notes, key=lambda x: (x.start, -x.velocity)):
        if out and nt.start < out[-1].end - 0.01:
            prev = out[-1]
            if nt.start - prev.start >= min_len:
                prev.end = nt.start
                out.append(nt)
            elif nt.velocity > prev.velocity:
                out[-1] = nt
            continue
        out.append(nt)
    return [n for n in out if n.end - n.start >= min_len]


def merge_same_pitch(notes: list[Note], gap=0.02) -> list[Note]:
    out: list[Note] = []
    for nt in notes:
        if out and out[-1].pitch == nt.pitch and nt.start - out[-1].end <= gap:
            out[-1].end = max(out[-1].end, nt.end)
        else:
            out.append(nt)
    return out


STEM_SETTINGS = {
    'bass': dict(onset_thresh=0.35, frame_thresh=0.22, min_frames=6, lo=28, hi=64, mono=True),
    'vocals': dict(onset_thresh=0.45, frame_thresh=0.27, min_frames=7, lo=48, hi=88, mono=True),
    'other': dict(onset_thresh=0.5, frame_thresh=0.3, min_frames=9, lo=36, hi=100, mono=False),
}


def transcribe_stem(stem: str, audio: np.ndarray, rate: int, progress=None) -> list[Note]:
    cfg = STEM_SETTINGS[stem]
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if np.max(np.abs(mono)) < 1e-4:
        return []
    mono = mono / (np.max(np.abs(mono)) + 1e-9) * 0.9        # дорожки бывают тихими
    frames, onsets = predict(mono, rate, progress)
    notes = extract_notes(frames, onsets, cfg['onset_thresh'], cfg['frame_thresh'], cfg['min_frames'],
                          cfg['lo'], cfg['hi'])
    if cfg['mono']:
        notes = merge_same_pitch(to_monophonic(notes))
    return notes


# ----------------------------------------------------------------- ударные
DRUM_LANES = [('kick', 36, 'Бочка'), ('snare', 38, 'Малый'), ('hat', 42, 'Хэт')]


def transcribe_drums(audio: np.ndarray, rate: int) -> list[Note]:
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if rate != SR:
        from math import gcd
        g = gcd(rate, SR)
        mono = resample_poly(mono, SR // g, rate // g)
    mono = mono.astype(np.float32)
    if np.max(np.abs(mono)) < 1e-5:
        return []
    mono = mono / np.max(np.abs(mono))
    n, hop = 1024, 256
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(mono, (n // 2, n)), n)[::hop]
    S = np.abs(np.fft.rfft(fr * np.hanning(n), axis=1))
    f = np.fft.rfftfreq(n, 1 / SR)
    bands = {'kick': (40, 130), 'snare': (1500, 5000), 'hat': (7000, 11000)}
    fps = SR / hop
    flux = {}
    for lane, (lo, hi) in bands.items():
        m = (f >= lo) & (f < hi)
        e = np.log1p(30 * S[:, m].sum(axis=1) / m.sum())
        fl = np.maximum(0, np.diff(e, prepend=e[0]))
        flux[lane] = np.convolve(fl, np.ones(2) / 2, mode='same')
    notes: list[Note] = []
    peaks = {}
    for lane, pitch, _ in DRUM_LANES:
        fl = flux[lane]
        thr = max(np.median(fl) + 4.0 * np.median(np.abs(fl - np.median(fl))), 0.35 * fl.max())
        dist = 0.045 if lane == 'hat' else 0.07
        pk = [i for i in argrelmax(fl, order=int(dist * fps))[0] if fl[i] >= thr]
        peaks[lane] = pk
    # «малый» — это широкополосный удар: он должен быть ярче в середине, чем в самых верхах (иначе это хэт)
    snare = []
    for i in peaks['snare']:
        a, b = max(0, i - 2), i + 3
        if flux['snare'][a:b].max() >= 0.8 * flux['hat'][a:b].max() or not any(abs(i - j) <= 2 for j in peaks['hat']):
            snare.append(i)
    peaks['snare'] = snare
    # у малого барабана есть «гул» в басах: слабый низ рядом с ударом малого — не бочка
    kn = flux['kick'] / (flux['kick'].max() + 1e-9)
    peaks['kick'] = [i for i in peaks['kick'] if not (any(abs(i - j) <= 2 for j in snare) and kn[max(0, i - 2):i + 3].max() < 0.6)]
    for lane, pitch, _ in DRUM_LANES:
        fl = flux[lane]
        for i in peaks[lane]:
            vel = int(np.clip(55 + 70 * fl[i] / fl.max(), 40, 127))
            notes.append(Note(i / fps, i / fps + 0.1, pitch, vel))
    return sorted(notes, key=lambda x: (x.start, x.pitch))
