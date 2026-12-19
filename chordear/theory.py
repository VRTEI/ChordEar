"""Музыкальная теория: имена нот, словарь аккордов, диатоника."""
from __future__ import annotations

import numpy as np

SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']
DEFAULT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
RU_SHARP = ['До', 'До♯', 'Ре', 'Ре♯', 'Ми', 'Фа', 'Фа♯', 'Соль', 'Соль♯', 'Ля', 'Ля♯', 'Си']
RU_FLAT = ['До', 'Ре♭', 'Ре', 'Ми♭', 'Ми', 'Фа', 'Соль♭', 'Соль', 'Ля♭', 'Ля', 'Си♭', 'Си']

_FLAT_MAJOR = {5, 10, 3, 8, 1, 6}   # F Bb Eb Ab Db Gb
_FLAT_MINOR = {2, 7, 0, 5, 10, 3}   # Dm Gm Cm Fm Bbm Ebm

MAJOR_SCALE = {0, 2, 4, 5, 7, 9, 11}
MINOR_SCALE = {0, 2, 3, 5, 7, 8, 10, 11}   # натуральный + гармонический


def prefers_flats(tonic: int, mode: str) -> bool:
    return tonic in (_FLAT_MAJOR if mode == 'major' else _FLAT_MINOR)


def names_for(flat: bool | None):
    if flat is None:
        return DEFAULT
    return FLAT if flat else SHARP


def ru_names_for(flat: bool | None):
    return RU_FLAT if flat else RU_SHARP


def key_label(tonic: int, mode: str) -> str:
    n = names_for(prefers_flats(tonic, mode))[tonic]
    return f"{n} {'major' if mode == 'major' else 'minor'}"


def key_label_ru(tonic: int, mode: str) -> str:
    n = ru_names_for(prefers_flats(tonic, mode))[tonic]
    return f"{n} {'мажор' if mode == 'major' else 'минор'}"


def relative_key(tonic: int, mode: str):
    return ((tonic + 9) % 12, 'minor') if mode == 'major' else ((tonic + 3) % 12, 'major')


# (ключ, суффикс, интервалы, веса, штраф сложности (в единицах косинуса), уровень словаря)
QUALITIES = [
    ('maj', '', (0, 4, 7), (1.0, 0.9, 0.85), 0.000, 0),
    ('min', 'm', (0, 3, 7), (1.0, 0.9, 0.85), 0.000, 0),
    ('7', '7', (0, 4, 7, 10), (1.0, 0.9, 0.85, 0.65), 0.045, 1),
    ('maj7', 'maj7', (0, 4, 7, 11), (1.0, 0.9, 0.85, 0.65), 0.055, 1),
    ('m7', 'm7', (0, 3, 7, 10), (1.0, 0.9, 0.85, 0.65), 0.045, 1),
    ('sus4', 'sus4', (0, 5, 7), (1.0, 0.9, 0.85), 0.070, 2),
    ('sus2', 'sus2', (0, 2, 7), (1.0, 0.9, 0.85), 0.070, 2),
    ('dim', 'dim', (0, 3, 6), (1.0, 0.9, 0.85), 0.070, 2),
    ('aug', 'aug', (0, 4, 8), (1.0, 0.9, 0.85), 0.090, 2),
    ('m7b5', 'm7♭5', (0, 3, 6, 10), (1.0, 0.9, 0.85, 0.65), 0.080, 2),
]
_MAJOR_FAMILY = {'maj', '7', 'maj7', 'sus4', 'sus2', 'aug'}


class Vocabulary:
    """Набор аккордов. Индекс K (последний) — «нет аккорда»."""

    LEVELS = {0: 'Простой (мажор / минор)', 1: 'Стандарт (+7, maj7, m7)', 2: 'Полный (+sus, dim, aug, m7♭5)'}

    def __init__(self, level: int = 1):
        self.level = level
        T, roots, qidx, pen, pcs, fam = [], [], [], [], [], []
        for qi, (qk, suf, iv, w, p, lv) in enumerate(QUALITIES):
            if lv > level:
                continue
            for r in range(12):
                t = np.zeros(12)
                mask = np.zeros(12, bool)
                for i, x in zip(iv, w):
                    t[(r + i) % 12] = x
                    mask[(r + i) % 12] = True
                T.append(t / np.linalg.norm(t))
                roots.append(r)
                qidx.append(qi)
                pen.append(p)
                pcs.append(mask)
                fam.append('maj' if qk in _MAJOR_FAMILY else 'min')
        self.templates = np.array(T)
        self.roots = np.array(roots)
        self.qidx = np.array(qidx)
        self.penalty = np.array(pen)
        self.pcs = np.array(pcs)
        self.family = np.array(fam)
        self.K = len(T)
        self.N = self.K
        self._diat_cache = {}

    def label(self, k: int, flat: bool | None = None) -> str:
        if k >= self.K:
            return 'N.C.'
        return names_for(flat)[self.roots[k]] + QUALITIES[self.qidx[k]][1]

    def notes(self, k: int, flat: bool | None = None) -> list[str]:
        if k >= self.K:
            return []
        nm = names_for(flat)
        r = self.roots[k]
        return [nm[(r + i) % 12] for i in QUALITIES[self.qidx[k]][2]]

    def root(self, k: int) -> int:
        return -1 if k >= self.K else int(self.roots[k])

    def is_minor(self, k: int) -> bool:
        return k < self.K and self.family[k] == 'min'

    def diatonic_mask(self, tonic: int, mode: str) -> np.ndarray:
        key = (tonic, mode)
        if key not in self._diat_cache:
            scale = MAJOR_SCALE if mode == 'major' else MINOR_SCALE
            sm = np.zeros(12, bool)
            for s in scale:
                sm[(tonic + s) % 12] = True
            self._diat_cache[key] = np.all(~self.pcs | sm[None, :], axis=1)
        return self._diat_cache[key]

    def key_function_weights(self, tonic: int, mode: str) -> np.ndarray:
        """Вес аккорда как свидетельства в пользу тональности (тоника, доминанта, субдоминанта)."""
        w = np.zeros(self.K)
        diat = self.diatonic_mask(tonic, mode)
        w += np.where(diat, 1.0, -0.5)
        tfam = 'maj' if mode == 'major' else 'min'
        for k in range(self.K):
            r = (self.roots[k] - tonic) % 12
            q = QUALITIES[self.qidx[k]][0]
            if r == 0 and self.family[k] == tfam and q in ('maj', 'min', 'maj7', 'm7'):
                w[k] += 1.5
            elif r == 7 and q in ('maj', '7'):
                w[k] += 0.7
            elif r == 5 and q in ('maj', 'min', 'maj7', 'm7'):
                w[k] += 0.4
        return w
