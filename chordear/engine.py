"""Два режима: точный разбор файла целиком и анализ живого звука."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from math import gcd

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample_poly

from .chords import (ChordModel, FixedLagViterbi, best_key, find_loop, key_scores, smooth_short,
                     viterbi)
from .dsp import (TARGET_SR, ChromaExtractor, OnsetEnvelope, _autocorr, _refine_period,
                  estimate_tempo)
from .theory import Vocabulary, prefers_flats

WIN = 4096
# параметры «гармонического» слоя (подавление мелодии)
HARM_MEDIAN_SEC = 0.7     # медианный фильтр по времени: быстрые ноты мелодии пропадают, аккорд остаётся
HARM_SMOOTH_SEC = 0.2
HARM_SWITCH = 8.0         # стоимость смены аккорда (в мелодии смены частые, в гармонии — реже)
HARM_MIN_SEG = 0.4        # аккорд короче этого в прогрессию не попадает
HARM_LIVE_FRAMES = 1      # живой режим: медиана по кадрам только добавляет задержку, регистр уже подавляет мелодию


class Cancelled(Exception):
    pass


# ====================================================================== файл
@dataclass
class Analysis:
    duration: float
    hop_sec: float
    chroma: np.ndarray            # (T,12) хрома гармонии (без верхнего регистра, медиана по времени)
    notes: np.ndarray             # (T,12) все звучащие ноты (как есть, лёгкое сглаживание)
    silent: np.ndarray            # (T,)
    tuning_cents: float
    tempo: float | None
    tempo_conf: float
    tempo_track: list = field(default_factory=list)   # (t, bpm, conf)
    beat_phase: float = 0.0
    vocab: Vocabulary | None = None
    key: tuple = (0, 'major', 0.0)
    path: np.ndarray | None = None
    segments: list = field(default_factory=list)       # (t0, t1, state)

    @property
    def flat(self) -> bool:
        return prefers_flats(self.key[0], self.key[1])

    def decode(self, level: int) -> None:
        """Декодирование аккордов по готовой хромаграмме (быстро; меняется словарь аккордов)."""
        vocab = Vocabulary(level)
        model = ChordModel(vocab, self.hop_sec, switch_cost=HARM_SWITCH)
        w = (~self.silent).astype(float)
        mean_chroma = (self.notes * w[:, None]).sum(0)
        scores = key_scores(mean_chroma)
        key = best_key(scores)
        path = None
        for _ in range(3):
            E = model.emission(self.chroma, self.silent, model.key_bonus(key[0], key[1]))
            path = smooth_short(viterbi(E, model.switch_cost), max(1, int(round(HARM_MIN_SEG / self.hop_sec))))
            hist = np.bincount(path, minlength=vocab.K + 1) * self.hop_sec
            new_key = best_key(key_scores(mean_chroma, vocab, hist))
            if new_key[:2] == key[:2]:
                key = new_key
                break
            key = new_key
        self.vocab, self.key, self.path = vocab, key, path
        self.segments = _segments(path, self.hop_sec, self.duration)

    def loop(self):
        """Повторяющаяся прогрессия: список состояний или None."""
        states = [st for _, _, st in self.segments if st < self.vocab.K]
        r = find_loop(states)
        return r[0] if r else None

    def state_at(self, t: float):
        for i, (t0, t1, s) in enumerate(self.segments):
            if t0 <= t < t1:
                nxt = self.segments[i + 1] if i + 1 < len(self.segments) else None
                return s, (t0, t1), nxt
        if self.segments:
            return self.segments[-1][2], (self.segments[-1][0], self.segments[-1][1]), None
        return None, (0, 0), None


def _segments(path: np.ndarray, hop: float, duration: float):
    starts = np.r_[0, np.nonzero(np.diff(path))[0] + 1]
    ends = np.r_[starts[1:], len(path)]
    segs = []
    for s, e in zip(starts, ends):
        t0 = 0.0 if s == 0 else s * hop - hop / 2
        t1 = duration if e == len(path) else e * hop - hop / 2
        segs.append((float(t0), float(t1), int(path[s])))
    return segs


def to_analysis_rate(mono: np.ndarray, rate: int) -> np.ndarray:
    if rate == TARGET_SR:
        return mono.astype(np.float32)
    g = gcd(int(rate), TARGET_SR)
    return resample_poly(mono, TARGET_SR // g, int(rate) // g).astype(np.float32)


def analyze_audio(data: np.ndarray, rate: int, level: int = 1, progress=None, cancelled=None) -> Analysis:
    """data: (n, ch) float32. Возвращает готовый разбор: аккорды, тональность, темп."""
    prog = progress or (lambda f, msg='': None)

    def check():
        if cancelled and cancelled():
            raise Cancelled()

    mono = data.mean(axis=1) if data.ndim == 2 else data
    duration = len(mono) / rate
    prog(0.02, 'Подготовка звука…')
    x = to_analysis_rate(mono, rate)
    sr = float(TARGET_SR)
    hop = 512
    hop_sec = hop / sr
    cx = ChromaExtractor(sr, WIN)

    xp = np.concatenate([np.zeros(WIN // 2, np.float32), x, np.zeros(WIN, np.float32)])
    T = len(x) // hop + 1
    view = np.lib.stride_tricks.sliding_window_view(xp, WIN)[::hop][:T]
    rms = np.sqrt(np.mean(view.astype(np.float64) ** 2, axis=1)) if T < 4000 else \
        np.concatenate([np.sqrt(np.mean(view[s:s + 2000].astype(np.float64) ** 2, axis=1)) for s in range(0, T, 2000)])
    ref = np.percentile(rms, 95) if rms.max() > 0 else 1.0
    silent = (rms < 1e-3) | (rms < ref * 10 ** (-55 / 20))

    # проход 1: строй
    prog(0.05, 'Определяю строй…')
    z, w = 0j, 0.0
    chunk = 128
    for s in range(0, T, chunk * 2):
        check()
        e = min(T, s + chunk)
        X = cx.spectrum(np.ascontiguousarray(view[s:e]))
        ok = ~silent[s:e]
        if ok.any():
            zz, ww = cx.tuning_vote(X[ok])
            z += zz
            w += ww
    theta = ChromaExtractor.theta_from_vote(z, w)

    # проход 2: хрома (все ноты и гармония отдельно)
    full = np.zeros((T, 12))
    harm = np.zeros((T, 12))
    for s in range(0, T, chunk):
        check()
        e = min(T, s + chunk)
        X = cx.spectrum(np.ascontiguousarray(view[s:e]))
        full[s:e], harm[s:e] = cx.chroma_from_spectrum(X, theta)
        prog(0.10 + 0.60 * e / T, 'Распознаю аккорды…')
    full = full / (np.linalg.norm(full, axis=1, keepdims=True) + 1e-9)
    harm = harm / (np.linalg.norm(harm, axis=1, keepdims=True) + 1e-9)
    n_med = max(1, int(round(HARM_MEDIAN_SEC / hop_sec)) | 1)
    harm = median_filter(harm, size=(n_med, 1), mode='nearest')
    harm = uniform_filter1d(harm, size=max(1, int(round(HARM_SMOOTH_SEC / hop_sec))), axis=0, mode='nearest')
    notes = uniform_filter1d(full, size=max(1, int(round(0.12 / hop_sec))), axis=0, mode='nearest')

    # темп
    prog(0.72, 'Определяю темп…')
    ons = OnsetEnvelope(sr)
    env = ons.offline(x)
    tempo, tconf, track = global_tempo(env, ons.fps)
    check()

    from .notesproc import estimate_beat_phase
    phase = estimate_beat_phase(env, ons.fps, tempo) if tempo else 0.0
    a = Analysis(duration=duration, hop_sec=hop_sec, chroma=harm, notes=notes, silent=silent,
                 tuning_cents=theta * 100.0, tempo=tempo, tempo_conf=tconf, tempo_track=track, beat_phase=phase)
    prog(0.92, 'Выбираю тональность и аккорды…')
    a.decode(level)
    prog(1.0, 'Готово')
    return a


def global_tempo(env: np.ndarray, fps: float):
    """Глобальный темп трека + локальные оценки по окнам 10 с."""
    if len(env) < fps * 6:
        r = estimate_tempo(env, fps)
        return (r[0], r[1], []) if r else (None, 0.0, [])
    win, step = int(10 * fps), int(2 * fps)
    track = []
    for s in range(0, max(1, len(env) - win + 1), step):
        r = estimate_tempo(env[s:s + win], fps)
        if r:
            track.append((float((s + win / 2) / fps), float(r[0]), float(r[1])))
    good = [(t, b, c) for t, b, c in track if c > 0.05]
    if not good:
        return None, 0.0, track
    grid = np.arange(60, 200.01, 0.5)
    dens = np.zeros_like(grid)
    for _, b, c in good:
        dens += c * np.exp(-0.5 * ((grid - b) / 1.5) ** 2)
    seed = float(grid[np.argmax(dens)])
    near = [(b, c) for _, b, c in good if abs(b - seed) / seed < 0.03]
    bs = np.array([b for b, _ in near])
    cs = np.array([c for _, c in near])
    seed = float(np.sum(bs * cs) / np.sum(cs))
    conf = float(np.mean(cs))
    # тонкая подгонка по всей длине (точнее для ровного темпа)
    ac = _autocorr(env.astype(np.float64))
    L0 = 60.0 * fps / seed
    P = _refine_period(ac, L0, 48, len(ac) * 0.9)
    full = 60.0 * fps / P
    bpm = full if abs(full - seed) / seed < 0.02 else seed
    return float(bpm), conf, track


def _debounce(segs, min_len: float = 0.3):
    """Склеивает внутренние «мигающие» сегменты короче min_len с предыдущим (последний не трогаем)."""
    out = []
    for i, (t0, t1, st) in enumerate(segs):
        if out and i < len(segs) - 1 and (t1 - t0) < min_len:
            out[-1] = (out[-1][0], t1, out[-1][2])
        elif out and out[-1][2] == st:
            out[-1] = (out[-1][0], t1, st)
        else:
            out.append((t0, t1, st))
    return out


# ====================================================================== живой звук
class LiveAnalyzer:
    HOP = 1024

    def __init__(self, sr: float, level: int = 1, lag: int = 4):
        self.sr = sr
        self.cx = ChromaExtractor(sr, WIN)
        self.ons = OnsetEnvelope(sr)
        self.hop_sec = self.HOP / sr
        self.lock = threading.Lock()
        self.level_setting = level
        self.lag = lag
        self.reset()

    # -- настройки
    def reset(self):
        with self.lock:
            self._buf = np.zeros(0, np.float32)
            self._base = 0
            self._next_c = 0
            self._next_o = 0
            self._prev_lm = None
            self.env = deque(maxlen=int(13 * self.ons.fps))
            self._tz, self._tw, self.theta = 0j, 0.0, 0.0
            self._prev_c = None
            self._harm_buf = deque(maxlen=HARM_LIVE_FRAMES)
            self._seg_cache = (0.0, [], None)
            self.key_chroma = np.zeros(12)
            self.voiced_sec = 0.0
            self.key = None
            self._key_cand, self._key_cnt = None, 0
            self.tempo = None
            self._tempo_hist = deque(maxlen=6)
            self._since_tempo = 0
            self._since_key = 0
            self.total = 0
            self.level_db = -90.0
            self.chroma_now = np.zeros(12)
            self._setup_model()

    def _setup_model(self):
        self.vocab = Vocabulary(self.level_setting)
        self.model = ChordModel(self.vocab, self.hop_sec, switch_cost=HARM_SWITCH)
        self.dec = FixedLagViterbi(self.vocab.K + 1, self.model.switch_cost, self.lag)
        self.bonus = self.model.key_bonus(*(self.key[:2] if self.key else (None, None)))
        self.hist = np.zeros(self.vocab.K + 1)
        self.segs: list[list] = []
        self._times = deque(maxlen=self.lag + 1)
        self.state = self.vocab.N
        self.prov = self.vocab.N

    def configure(self, level: int | None = None, lag: int | None = None):
        with self.lock:
            if level is not None:
                self.level_setting = level
            if lag is not None:
                self.lag = lag
            self._setup_model()

    # -- поток
    def feed(self, x: np.ndarray):
        if len(x) == 0:
            return
        with self.lock:
            self._buf = np.concatenate([self._buf, x.astype(np.float32, copy=False)])
            self.total += len(x)
            rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
            self.level_db = 20 * np.log10(rms + 1e-9)
            end = self._base + len(self._buf)
            ons = self.ons
            while self._next_o + ons.N <= end:
                s = self._next_o - self._base
                lm = ons.logmel(self._buf[s:s + ons.N][None, :])[0]
                self.env.append(0.0 if self._prev_lm is None else float(ons.flux(self._prev_lm, lm)))
                self._prev_lm = lm
                self._next_o += ons.HOP
                self._since_tempo += 1
            while self._next_c + WIN <= end:
                s = self._next_c - self._base
                self._chroma_step(self._buf[s:s + WIN], (self._next_c + WIN // 2) / self.sr)
                self._next_c += self.HOP
            keep = min(self._next_c, self._next_o)
            if keep > self._base:
                self._buf = self._buf[keep - self._base:]
                self._base = keep
            if self._since_tempo >= int(ons.fps):
                self._since_tempo = 0
                self._update_tempo()

    def _chroma_step(self, frame: np.ndarray, tc: float):
        cx = self.cx
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        silent = rms < 1e-3
        X = cx.spectrum(frame[None, :])
        if not silent:
            z, w = cx.tuning_vote(X)
            self._tz = self._tz * 0.985 + z
            self._tw = self._tw * 0.985 + w
            th = ChromaExtractor.theta_from_vote(self._tz, self._tw)
            if abs(th - self.theta) > 0.04:
                self.theta = th
        full, harm = cx.chroma_from_spectrum(X, self.theta)
        cn = full[0] / (np.linalg.norm(full[0]) + 1e-9)
        hn = harm[0] / (np.linalg.norm(harm[0]) + 1e-9)
        ns = cn if self._prev_c is None else 0.5 * cn + 0.5 * self._prev_c
        self._prev_c = cn
        self.chroma_now = ns
        self._harm_buf.append(hn)
        hs = np.median(np.stack(self._harm_buf), axis=0) if len(self._harm_buf) >= 3 else hn
        E = self.model.emission(hs[None, :], np.array([silent]), self.bonus)[0]
        self._times.append(tc)
        state, prov = self.dec.step(E)
        self.state, self.prov = state, prov
        tcm = self._times[0]
        h = self.hop_sec
        if self.segs and self.segs[-1][2] == state:
            self.segs[-1][1] = tcm + h / 2
        else:
            self.segs.append([tcm - h / 2 if self.segs else tcm - h / 2, tcm + h / 2, state])
        while len(self.segs) > 4000:
            self.segs.pop(0)
        decay = np.exp(-h / 60.0)
        self.hist *= decay
        self.hist[state] += h
        if not silent:
            self.key_chroma = self.key_chroma * np.exp(-h / 30.0) + cn
            self.voiced_sec += h
        self._since_key += 1
        if self._since_key >= int(1.0 / h):
            self._since_key = 0
            self._update_key()

    def _update_key(self):
        if self.voiced_sec < 6.0:
            return
        sc = key_scores(self.key_chroma, self.vocab, self.hist)
        k = best_key(sc)
        if self.key is None:
            if k[2] > 0.05 or self.voiced_sec > 15:
                self.key = k
                self.bonus = self.model.key_bonus(k[0], k[1])
            return
        if k[:2] == self.key[:2]:
            self.key = k
            self._key_cnt = 0
        else:
            if self._key_cand == k[:2]:
                self._key_cnt += 1
            else:
                self._key_cand, self._key_cnt = k[:2], 1
            if self._key_cnt >= 6 and k[2] > 0.15:
                self.key = k
                self.bonus = self.model.key_bonus(k[0], k[1])
                self._key_cnt = 0

    def _update_tempo(self):
        fps = self.ons.fps
        env = np.array(self.env, dtype=np.float64)
        env = env[-int(10 * fps):]
        r = estimate_tempo(env, fps)
        if r is None or r[1] < 0.05:
            return
        self._tempo_hist.append(r)
        bpms = np.array([b for b, _ in self._tempo_hist])
        ref = float(np.median(bpms))
        close = [(b, c) for b, c in self._tempo_hist if abs(b - ref) / ref < 0.03]
        if len(close) >= min(3, len(self._tempo_hist)):
            self.tempo = (float(np.mean([b for b, _ in close])), float(np.mean([c for _, c in close])))

    # -- для интерфейса
    def _clean_segments(self):
        """Прогрессия без «мигающих» аккордов + найденная петля; пересчитывается ~4 раза в секунду."""
        now = time.time()
        t_prev, segs, loop = self._seg_cache
        if now - t_prev > 0.25 or not segs:
            segs = _debounce([tuple(x) for x in self.segs], HARM_MIN_SEG)
            states = [st for _, _, st in segs if st < self.vocab.K]
            r = find_loop(states[-64:])
            loop = r[0] if r else None
            self._seg_cache = (now, segs, loop)
        else:   # только хвост обновляем всегда: последний сегмент растёт
            if self.segs and segs:
                last = self.segs[-1]
                if segs[-1][2] == last[2]:
                    segs = segs[:-1] + [(segs[-1][0], last[1], last[2])]
                    self._seg_cache = (t_prev, segs, loop)
        return segs, loop

    def snapshot(self) -> dict:
        with self.lock:
            flat = prefers_flats(*self.key[:2]) if self.key else None
            cn = self.chroma_now
            segs, loop = self._clean_segments()
            return dict(
                vocab=self.vocab, flat=flat, state=self.state, prov=self.prov,
                chroma=cn / (cn.max() + 1e-9), key=self.key, tempo=self.tempo,
                level_db=self.level_db, now=self.total / self.sr,
                segs=list(segs), loop=loop, tuning_cents=self.theta * 100.0,
                warm=self.voiced_sec < 6.0)
