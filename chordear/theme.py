"""Общие цвета, шрифты и мелкие помощники оформления."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont

BG = QColor('#11131c')
PANEL = QColor('#181b27')
LINE = QColor('#2a2f42')
TEXT = QColor('#eceff7')
MUTED = QColor('#8a93ad')
FONT = 'Bahnschrift'



def chord_color(root: int, minor: bool) -> QColor:
    if root < 0:
        return QColor('#4a5068')
    hue = ((root * 7) % 12) * 30          # соседние по квинтовому кругу — соседние цвета
    return QColor.fromHsv(hue, 150 if not minor else 125, 245 if not minor else 205)


def lerp_color(a: QColor, b: QColor, k: float) -> QColor:
    return QColor(int(a.red() + (b.red() - a.red()) * k), int(a.green() + (b.green() - a.green()) * k),
                  int(a.blue() + (b.blue() - a.blue()) * k))


def fmt_time(t: float) -> str:
    t = max(0, int(t))
    return f'{t // 60}:{t % 60:02d}'


def font(size: int, weight=QFont.Weight.Normal) -> QFont:
    f = QFont(FONT, size)
    f.setWeight(weight)
    f.setStyleHint(QFont.StyleHint.SansSerif)
    return f


