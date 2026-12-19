"""Распознавание аккордов (скрытая марковская модель) и тональности."""
from __future__ import annotations

from collections import deque

import numpy as np

from .theory import Vocabulary

REF_HOP = 1024 / 11025.0


class ChordModel:
    """Эмиссии: косинус хромы с шаблоном аккорда − штраф сложности + бонус диатоники."""

    def __init__(self, vocab: Vocabulary, hop_sec: float, beta0: float = 12.0,
                 switch_cost: float = 6.0, n_floor: float = 0.55, diatonic_bonus: float = 0.03,
                 complex_switch_extra: float = 3.0):
        self.vocab = vocab
        self.beta = beta0 * hop_sec / REF_HOP
        # переход в «сложный» аккорд (7-й, sus, dim…) дороже: в переходных кадрах смесь двух
        # трезвучий часто похожа на 7-й аккорд, а настоящие 7-е держатся дольше долей секунды
        extra = np.r_[np.where(vocab.penalty > 0, complex_switch_extra, 0.0), 0.0]
        self.switch_cost = switch_cost + extra
        self.n_floor = n_floor
        self.diatonic_bonus = diatonic_bonus

    def key_bonus(self, tonic: int | None, mode: str | None) -> np.ndarray | None:
        if tonic is None:
            return None
        return np.where(self.vocab.diatonic_mask(tonic, mode), self.diatonic_bonus, 0.0)

    def emission(self, chroma: np.ndarray, silent: np.ndarray, bonus: np.ndarray | None = None) -> np.ndarray:
        V = self.vocab
        chroma = np.atleast_2d(chroma)
        nrm = np.linalg.norm(chroma, axis=1, keepdims=True)
        c = chroma / (nrm + 1e-9)
        cos = c @ V.templates.T
        adj = cos - V.penalty[None, :]
        if bonus is not None:
            adj = adj + bonus[None, :]
        E = np.empty((chroma.shape[0], V.K + 1))
        E[:, :V.K] = self.beta * adj
        E[:, V.K] = self.beta * self.n_floor
        dead = silent | (nrm[:, 0] < 1e-6)
        E[dead, :V.K] = -50.0
        E[dead, V.K] = 50.0
        return E


def viterbi(E: np.ndarray, switch_cost: float) -> np.ndarray:
    T, S = E.shape
    delta = E[0].copy()
    bp = np.zeros((T, S), dtype=np.int16)
    ar = np.arange(S)
    for t in range(1, T):
        b = int(np.argmax(delta))
        jump = delta[b] - switch_cost
        use = jump > delta
        bp[t] = np.where(use, b, ar)
        delta = E[t] + np.where(use, jump, delta)
        delta -= delta.max()
    path = np.empty(T, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t][path[t]]
    return path


def smooth_short(path: np.ndarray, min_len: int) -> np.ndarray:
    """Убирает сегменты короче min_len кадров, присоединяя их к более длинному соседу."""
    path = path.copy()
    for _ in range(3):
        starts = np.r_[0, np.nonzero(np.diff(path))[0] + 1]
        ends = np.r_[starts[1:], len(path)]
        changed = False
        for i, (s, e) in enumerate(zip(starts, ends)):
            if e - s < min_len and len(starts) > 1:
                left = (ends[i - 1] - starts[i - 1]) if i > 0 else -1
                right = (ends[i + 1] - starts[i + 1]) if i + 1 < len(starts) else -1
                path[s:e] = path[starts[i - 1]] if left >= right else path[starts[i + 1]]
                changed = True
        if not changed:
            break
    return path


class FixedLagViterbi:
    """Онлайн-декодирование с задержкой lag кадров: стабильнее, чем «лучшее сейчас»."""

    def __init__(self, n_states: int, switch_cost: float, lag: int):
        self.S = n_states
        self.switch_cost = switch_cost
        self.lag = lag
        self.delta = None
        self.bps: deque = deque(maxlen=lag + 1)
        self.ar = np.arange(n_states)

    def step(self, e: np.ndarray):
        """Возвращает (состояние с задержкой lag, текущее предварительное состояние)."""
        if self.delta is None:
            delta = e.copy()
            bp = self.ar.copy()
        else:
            b = int(np.argmax(self.delta))
            jump = self.delta[b] - self.switch_cost
            use = jump > self.delta
            bp = np.where(use, b, self.ar)
            delta = e + np.where(use, jump, self.delta)
        delta -= delta.max()
        self.delta = delta
        self.bps.append(bp)
        s = int(np.argmax(delta))
        prov = s
        bps = list(self.bps)
        for bp_ in reversed(bps[1:]):
            s = int(bp_[s])
        return s, prov


# ---------------------------------------------------------------- тональность
_KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_KP_MAJ = np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400])
_KP_MIN = np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330])


def _corr_with_profiles(c: np.ndarray, prof: np.ndarray) -> np.ndarray:
    P = np.stack([np.roll(prof, t) for t in range(12)])
    Pz = P - P.mean(axis=1, keepdims=True)
    cz = c - c.mean()
    return (Pz @ cz) / (np.linalg.norm(Pz, axis=1) * np.linalg.norm(cz) + 1e-12)


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def key_scores(chroma_mean: np.ndarray, vocab: Vocabulary | None = None,
               chord_hist: np.ndarray | None = None) -> np.ndarray:
    """Оценки 24 тональностей: индексы 0..11 — мажор, 12..23 — минор."""
    c = np.asarray(chroma_mean, float)
    if c.sum() <= 1e-9:
        return np.zeros(24)
    c = c / c.sum()
    s_chroma = np.concatenate([
        0.5 * (_corr_with_profiles(c, _KK_MAJ) + _corr_with_profiles(c, _KP_MAJ)),
        0.5 * (_corr_with_profiles(c, _KK_MIN) + _corr_with_profiles(c, _KP_MIN)),
    ])
    total = _z(s_chroma)
    if vocab is not None and chord_hist is not None and chord_hist[:vocab.K].sum() > 1e-9:
        h = chord_hist[:vocab.K] / chord_hist[:vocab.K].sum()
        s_chord = np.array([float(h @ vocab.key_function_weights(t, 'major')) for t in range(12)] +
                           [float(h @ vocab.key_function_weights(t, 'minor')) for t in range(12)])
        total = 0.55 * total + 0.45 * _z(s_chord)
    return total


def best_key(scores: np.ndarray):
    """(тоника, лад, уверенность 0..1)."""
    order = np.argsort(scores)[::-1]
    i, j = int(order[0]), int(order[1])
    margin = float(scores[i] - scores[j])
    conf = float(np.clip(margin / 0.8, 0.0, 1.0))
    return (i % 12, 'major' if i < 12 else 'minor', conf)


def find_loop(states, max_period: int = 8, min_score: float = 0.65):
    """Ищет повторяющуюся последовательность аккордов (петлю). -> (список состояний, доля совпадений) или None."""
    seq = [int(x) for x in states]
    n = len(seq)
    if n < 6:
        return None
    best = None
    for p in range(2, min(max_period, n // 2) + 1):
        score = sum(seq[i] == seq[i + p] for i in range(n - p)) / (n - p)
        if score >= min_score and (best is None or score > best[1] + 0.05):
            best = (p, score)
    if best is None:
        return None
    p = best[0]
    pattern = []
    for ph in range(p):
        vals = seq[ph::p]
        pattern.append(max(set(vals), key=vals.count))
    if len(set(pattern)) < 2:
        return None
    return pattern, best[1]
