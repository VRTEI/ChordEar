"""Обработка сигнала: хромаграмма (NNLS + автоподстройка строя), onset-огибающая, темп."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import nnls
from scipy.signal import firwin, lfilter

TARGET_SR = 11025


# ---------------------------------------------------------------- децимация
class Decimator:
    """Потоковое понижение частоты дискретизации (ФНЧ + прореживание), без щелчков на стыках блоков."""

    def __init__(self, rate_in: int, target: int = TARGET_SR):
        self.factor = max(1, int(round(rate_in / target)))
        self.sr = rate_in / self.factor
        self._n = 0
        if self.factor > 1:
            self.b = firwin(32 * self.factor + 1, 0.9 / self.factor, window=('kaiser', 7.0))
            self.zi = np.zeros(len(self.b) - 1)

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.factor == 1:
            return x.astype(np.float32)
        y, self.zi = lfilter(self.b, [1.0], x, zi=self.zi)
        first = (-self._n) % self.factor
        self._n += len(x)
        return y[first::self.factor].astype(np.float32)


# ---------------------------------------------------------------- хрома
class ChromaExtractor:
    """Лог-частотный спектр (3 бина на полутон) -> NNLS по словарю нот с гармониками -> хрома.

    Строй подстраивается: центры бинов сдвигаются на theta полутонов.
    """

    BPS = 3
    M0 = 32.0
    M_END = 111.0
    NOTE_LO, NOTE_HI = 33, 93
    N_HARM = 8
    HARM_DECAY = 0.7
    # для «гармонической» хромы верхний регистр (там поёт мелодия) учитывается слабее
    HARM_MID = 0.45     # ноты MIDI 67..76
    HARM_HIGH = 0.12    # выше 76

    def __init__(self, sr: float, n_win: int = 4096):
        self.sr = sr
        self.n_win = n_win
        self.n_fft = n_win * 2
        self.win = np.hanning(n_win + 1)[:-1].astype(np.float32)
        self.df = sr / self.n_fft
        self.nbins = int(round((self.M_END - self.M0) * self.BPS)) + 1
        self._idx_cache: dict[int, np.ndarray] = {}
        self.D = self._build_dictionary()
        notes = np.arange(self.NOTE_LO, self.NOTE_HI + 1)
        self.note_pc = notes % 12
        self.note_w = np.where((notes >= 40) & (notes <= 88), 1.0, 0.6)
        self.harm_w = np.where(notes <= 66, np.where(notes < 40, 0.8, 1.0),
                               np.where(notes <= 76, self.HARM_MID, self.HARM_HIGH))

    # -- словарь нот
    def _build_dictionary(self):
        notes = np.arange(self.NOTE_LO, self.NOTE_HI + 1)
        D = np.zeros((self.nbins, len(notes)))
        for j, m in enumerate(notes):
            for h in range(1, self.N_HARM + 1):
                p = (m + 12 * np.log2(h) - self.M0) * self.BPS
                if p > self.nbins + 1:
                    break
                w = self.HARM_DECAY ** (h - 1)
                lo = int(np.floor(p)) - 2
                for b in range(max(lo, 0), min(lo + 5, self.nbins - 1) + 1):
                    D[b, j] += w * np.exp(-0.5 * ((b - p) / 0.7) ** 2)
        return np.ascontiguousarray(D)

    # -- банк фильтров (индексы бинов БПФ для max-pooling)
    def _indices(self, theta: float) -> np.ndarray:
        key = int(round(theta * 20))
        if key in self._idx_cache:
            return self._idx_cache[key]
        th = key / 20.0
        K = self.n_fft // 2 + 1
        m = self.M0 + np.arange(self.nbins) / self.BPS
        fc = 440.0 * 2 ** ((m - 69 + th) / 12)
        lo = fc * 2 ** (-1 / 72)
        hi = fc * 2 ** (1 / 72)
        i0 = np.floor(lo / self.df).astype(int)
        i1 = np.ceil(hi / self.df).astype(int)
        c = np.round(fc / self.df).astype(int)
        i0 = np.minimum(i0, c - 1)
        i1 = np.maximum(i1, c + 1)
        i0 = np.clip(i0, 0, K - 1)
        i1 = np.clip(i1, 0, K - 1)
        i1 = np.maximum(i1, i0)
        width = int((i1 - i0).max()) + 1
        idx = i0[:, None] + np.minimum(np.arange(width)[None, :], (i1 - i0)[:, None])
        self._idx_cache[key] = idx
        return idx

    def spectrum(self, frames: np.ndarray) -> np.ndarray:
        """frames (T, n_win) -> амплитудный спектр (T, n_fft/2+1)."""
        return np.abs(np.fft.rfft(frames * self.win, self.n_fft, axis=1)).astype(np.float32)

    def logfreq(self, X: np.ndarray, theta: float = 0.0) -> np.ndarray:
        idx = self._indices(theta)
        out = np.empty((X.shape[0], idx.shape[0]), np.float32)
        step = 32
        for s in range(0, X.shape[0], step):
            out[s:s + step] = X[s:s + step][:, idx].max(axis=2)
        return out

    @staticmethod
    def preprocess(L: np.ndarray) -> np.ndarray:
        mx = L.max(axis=1, keepdims=True) + 1e-9
        C = np.log1p(30.0 * L / mx) / np.log1p(30.0)
        bg = uniform_filter1d(C, size=33, axis=1, mode='nearest')
        return np.maximum(C - bg, 0.0)

    def chroma_from_spectrum(self, X: np.ndarray, theta: float = 0.0):
        """-> (полная хрома: все звучащие ноты, хрома гармонии: без верхнего регистра), обе (T, 12)."""
        R = self.preprocess(self.logfreq(X, theta)).astype(np.float64)
        full = np.zeros((X.shape[0], 12))
        harm = np.zeros((X.shape[0], 12))
        for t in range(R.shape[0]):
            if R[t].max() <= 1e-6:
                continue
            a, _ = nnls(self.D, R[t], maxiter=400)
            np.add.at(full[t], self.note_pc, a * self.note_w)
            np.add.at(harm[t], self.note_pc, a * self.harm_w)
        return full, harm

    # -- оценка строя
    def tuning_vote(self, X: np.ndarray):
        """Возвращает (сумма комплексных голосов, сумма весов). Угол/2π = сдвиг строя в полутонах."""
        k_lo, k_hi = int(100 / self.df), int(2500 / self.df)
        S = X[:, k_lo - 1:k_hi + 2]
        mid, left, right = S[:, 1:-1], S[:, :-2], S[:, 2:]
        thr = 0.05 * (X.max() + 1e-12)
        peak = (mid > left) & (mid >= right) & (mid > thr)
        if not peak.any():
            return 0j, 0.0
        eps = 1e-9
        a, b, c = np.log(left + eps), np.log(mid + eps), np.log(right + eps)
        den = a - 2 * b + c
        safe = np.where(np.abs(den) > 1e-9, den, 1.0)
        delta = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / safe, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        k = np.arange(k_lo, k_hi + 1)[None, :]
        f = (k + delta) * self.df
        pitch = 12 * np.log2(np.maximum(f, 1.0) / 440.0)
        dev = pitch - np.round(pitch)
        w = mid[peak].astype(np.float64)
        z = np.sum(w * np.exp(2j * np.pi * dev[peak]))
        return z, float(w.sum())

    @staticmethod
    def theta_from_vote(z: complex, w: float) -> float:
        if w <= 0 or abs(z) / w < 0.15:
            return 0.0
        return float(np.angle(z) / (2 * np.pi))


# ---------------------------------------------------------------- onset-огибающая и темп
class OnsetEnvelope:
    N = 1024
    HOP = 256
    NB = 40

    def __init__(self, sr: float):
        self.sr = sr
        self.fps = sr / self.HOP
        self.win = np.hanning(self.N + 1)[:-1].astype(np.float32)
        freqs = np.fft.rfftfreq(self.N, 1 / sr)
        edges = np.geomspace(60.0, min(sr / 2 - 100, 5000.0), self.NB + 2)
        fb = np.zeros((self.NB, len(freqs)), np.float32)
        for i in range(self.NB):
            l, c, r = edges[i], edges[i + 1], edges[i + 2]
            up = (freqs - l) / (c - l)
            dn = (r - freqs) / (r - c)
            fb[i] = np.maximum(0, np.minimum(up, dn))
        self.fb = fb

    def logmel(self, frames: np.ndarray) -> np.ndarray:
        A = np.abs(np.fft.rfft(frames * self.win, self.N, axis=1)) / (self.N / 4)
        P = (A ** 2) @ self.fb.T
        return np.log1p(1e4 * P).astype(np.float32)

    @staticmethod
    def flux(prev_lm: np.ndarray, lm: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, lm - prev_lm).mean(axis=-1)

    def offline(self, x: np.ndarray) -> np.ndarray:
        n = (len(x) - self.N) // self.HOP + 1
        if n < 2:
            return np.zeros(0, np.float32)
        lms = []
        for s in range(0, n, 512):
            e = min(n, s + 512)
            frames = np.stack([x[i * self.HOP:i * self.HOP + self.N] for i in range(s, e)])
            lms.append(self.logmel(frames))
        lm = np.concatenate(lms)
        env = self.flux(lm[:-1], lm[1:])
        return np.concatenate([[0.0], env]).astype(np.float32)


def _autocorr(x: np.ndarray) -> np.ndarray:
    n = len(x)
    x = x - x.mean()
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (n - np.arange(n))
    return ac / (ac[0] + 1e-12)


def _refine_period(ac: np.ndarray, L0: float, kmax: int, maxlag: float):
    ks, pos, wts = [], [], []
    for k in range(1, kmax + 1):
        c = k * L0
        if c + 0.4 * L0 > maxlag:
            break
        r = min(max(1.5, 0.03 * k * L0), 0.4 * L0)
        a, b = int(np.floor(c - r)), int(np.ceil(c + r))
        seg = ac[a:b + 1]
        j = int(np.argmax(seg))
        p = a + j
        if 0 < j < len(seg) - 1:
            y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]
            den = y0 - 2 * y1 + y2
            if abs(den) > 1e-12:
                p += float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        ks.append(k)
        pos.append(p)
        wts.append(max(float(seg[j]), 0.01))
    if not ks:
        return L0
    ks, pos, wts = np.array(ks, float), np.array(pos), np.array(wts)
    P = float(np.sum(wts * ks * pos) / np.sum(wts * ks * ks))
    return P if abs(P - L0) / L0 < 0.05 else L0


def estimate_tempo(env: np.ndarray, fps: float, lo: float = 60.0, hi: float = 200.0, kmax: int = 8):
    """Темп по огибающей onset: автокорреляция + суммирование субгармоник + тонкая подгонка.

    Возвращает (bpm, уверенность 0..1) или None.
    """
    n = len(env)
    if n < fps * 4:
        return None
    if np.std(env) < 1e-6:
        return None
    ac = _autocorr(env.astype(np.float64))
    maxlag = n * 0.6
    bpms = np.arange(lo, hi + 0.01, 0.25)
    L = 60.0 * fps / bpms
    score = np.zeros_like(bpms)
    for k, w in ((1, 1.0), (2, 0.7), (3, 0.4), (4, 0.5)):
        pos = k * L
        v = np.interp(np.minimum(pos, len(ac) - 1), np.arange(len(ac)), ac)
        score += w * np.where(pos < maxlag, np.maximum(v, 0), 0)
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.7) ** 2)
    i = int(np.argmax(score * prior))
    L0 = float(L[i])
    P = _refine_period(ac, L0, kmax, maxlag)
    conf = float(np.clip(np.interp(P, np.arange(len(ac)), ac), 0, 1))
    return 60.0 * fps / P, conf
