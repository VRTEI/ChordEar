"""Окно приложения ChordEar: «Гармония» (прогрессия по всему треку) и «Ноты сейчас»."""
from __future__ import annotations

import os
import sys
import threading
from bisect import bisect_right

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QScrollArea, QSlider, QStackedWidget, QVBoxLayout,
                               QWidget)

from . import audio_io
from .engine import Analysis, Cancelled, LiveAnalyzer, analyze_audio
from .stems_ui import StemsPage
from .theme import BG, FONT, LINE, MUTED, PANEL, TEXT, chord_color, fmt_time, font, lerp_color
from .theory import Vocabulary, key_label, key_label_ru, names_for, relative_key

LAG_CHOICES = [('Быстро', 2), ('Сбалансированно', 4), ('Стабильно', 7)]
NOTE_THRESHOLD = 0.40     # нота считается звучащей, если её сила ≥ 40% от самой сильной


def sounding_notes(chroma: np.ndarray, limit: int = 6):
    """[(нота 0..11, сила 0..1)] по убыванию силы — только то, что реально звучит."""
    mx = float(np.max(chroma)) if len(chroma) else 0.0
    if mx <= 1e-6:
        return []
    v = chroma / mx
    order = [int(i) for i in np.argsort(-v) if v[i] >= NOTE_THRESHOLD][:limit]
    return [(i, float(v[i])) for i in order]


# ----------------------------------------------------------------- виджеты
class Card(QFrame):
    """Скруглённая панель; необязательное цветное свечение от текущего аккорда."""

    def __init__(self, glow: bool = False):
        super().__init__()
        self.glow = glow
        self.color = QColor('#4a5068')
        self.target = QColor('#4a5068')

    def tick(self):
        if self.glow:
            self.color = lerp_color(self.color, self.target, 0.22)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawRoundedRect(r, 14, 14)
        if self.glow:
            g = QRadialGradient(QPointF(self.width() * 0.16, 70), self.width() * 0.6)
            c0, c1 = QColor(self.color), QColor(self.color)
            c0.setAlpha(80)
            c1.setAlpha(0)
            g.setColorAt(0, c0)
            g.setColorAt(1, c1)
            p.setBrush(g)
            p.drawRoundedRect(r, 14, 14)


class ProgressionChart(QWidget):
    """Прогрессия аккордов по всему треку: ячейки по порядку, текущая подсвечена."""

    seek_requested = Signal(float)
    CH, GAP, PAD, MIN_CW = 60, 8, 12, 96

    def __init__(self):
        super().__init__()
        self.cells: list = []      # (t0, подпись, корень, минор)
        self.cur = -1
        self.clickable = False
        self.played_dim = False

    def set_cells(self, cells, clickable: bool):
        self.cells, self.clickable = cells, clickable
        self._relayout()
        self.update()

    def set_current(self, cur: int):
        if cur != self.cur:
            self.cur = cur
            self.update()

    def _cols(self) -> int:
        return max(1, (self.width() - 2 * self.PAD + self.GAP) // (self.MIN_CW + self.GAP))

    def _relayout(self):
        rows = -(-len(self.cells) // self._cols()) if self.cells else 1
        self.setMinimumHeight(rows * (self.CH + self.GAP) + 2 * self.PAD - self.GAP)

    def resizeEvent(self, e):
        self._relayout()
        super().resizeEvent(e)

    def cell_rect(self, i: int) -> QRectF:
        cols = self._cols()
        cw = (self.width() - 2 * self.PAD - (cols - 1) * self.GAP) / cols
        row, col = divmod(i, cols)
        return QRectF(self.PAD + col * (cw + self.GAP), self.PAD + row * (self.CH + self.GAP), cw, self.CH)

    def mousePressEvent(self, e):
        if not self.clickable:
            return
        for i in range(len(self.cells)):
            if self.cell_rect(i).contains(e.position()):
                self.seek_requested.emit(float(self.cells[i][0]))
                return

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.cells:
            p.setPen(MUTED)
            p.setFont(font(12))
            p.drawText(QRectF(0, 0, self.width(), 80), Qt.AlignmentFlag.AlignCenter,
                       'Здесь появится прогрессия аккордов')
            return
        top, bottom = ev.rect().top(), ev.rect().bottom()
        for i, (t0, label, root, minor) in enumerate(self.cells):
            r = self.cell_rect(i)
            if r.bottom() < top - 4 or r.top() > bottom + 4:
                continue
            col = chord_color(root, minor) if root >= 0 else QColor('#2a2f42')
            current = i == self.cur
            if self.played_dim and i > self.cur:
                col = lerp_color(col, PANEL, 0.45)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(r, 8, 8)
            if current:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(TEXT, 3))
                p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), 9, 9)
            dark = QColor('#10121a') if root >= 0 else MUTED
            p.setPen(dark)
            p.setFont(font(17, QFont.Weight.DemiBold))
            p.drawText(r.adjusted(0, -6, 0, -6), Qt.AlignmentFlag.AlignCenter, label)
            p.setFont(font(8))
            d2 = QColor(dark)
            d2.setAlpha(170)
            p.setPen(d2)
            p.drawText(r.adjusted(8, 0, -8, -5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                       fmt_time(t0))


class NoteChips(QWidget):
    """Все звучащие сейчас ноты: цветные — входят в аккорд гармонии, серые — нет."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(86)
        self.items: list = []     # (имя, сила, в_аккорде)
        self.color = QColor('#4a5068')

    def set_items(self, items, color):
        self.items, self.color = items, color
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.items:
            p.setPen(MUTED)
            p.setFont(font(12))
            p.drawText(QRectF(0, 0, self.width(), self.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       'Тишина')
            return
        w = 58
        gap = 8
        for i, (name, strength, inside) in enumerate(self.items):
            x = i * (w + gap)
            r = QRectF(x, 8, w, 70)
            p.setPen(Qt.PenStyle.NoPen)
            if inside:
                p.setBrush(self.color)
                p.drawRoundedRect(r, 10, 10)
                p.setPen(QColor('#10121a'))
            else:
                p.setBrush(QColor('#262b3f'))
                p.drawRoundedRect(r, 10, 10)
                p.setPen(QPen(QColor('#4a5272'), 1.5, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 9, 9)
                p.setPen(QColor('#aab2cc'))
            p.setFont(font(22, QFont.Weight.DemiBold))
            p.drawText(r.adjusted(0, -4, 0, -4), Qt.AlignmentFlag.AlignCenter, name)


class ChromaKeys(QWidget):
    """12 столбиков — сила каждой ноты; ноты аккорда гармонии подсвечены."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.values = np.zeros(12)
        self.tones: set[int] = set()
        self.color = QColor('#4a5068')
        self.flat = None

    def set_state(self, values, tones, color, flat):
        self.values, self.tones, self.color, self.flat = values, tones, color, flat
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        gap = 6
        bw = (w - gap * 11) / 12
        names = names_for(self.flat)
        top, bottom = 4, h - 22
        for i in range(12):
            x = i * (bw + gap)
            v = float(np.clip(self.values[i], 0, 1))
            on = i in self.tones
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#1d2130'))
            p.drawRoundedRect(QRectF(x, top, bw, bottom - top), 4, 4)
            col = QColor(self.color) if on else QColor('#59617c')
            hh = max(3.0, (bottom - top) * v)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x, bottom - hh, bw, hh), 4, 4)
            p.setPen(TEXT if on else MUTED)
            p.setFont(font(8, QFont.Weight.DemiBold if on else QFont.Weight.Normal))
            p.drawText(QRectF(x - 4, bottom + 3, bw + 8, 16), Qt.AlignmentFlag.AlignCenter, names[i])


class LevelBar(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(5)
        self.v = 0.0

    def set_level(self, db: float):
        self.v = float(np.clip((db + 60) / 60, 0, 1))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#1d2130'))
        p.drawRoundedRect(self.rect(), 2.5, 2.5)
        p.setBrush(QColor('#7f93ff'))
        p.drawRoundedRect(QRectF(0, 0, self.width() * self.v, self.height()), 2.5, 2.5)


class InfoBlock(QWidget):
    def __init__(self, caption: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        cap = QLabel(caption)
        cap.setStyleSheet(f'color: {MUTED.name()}; font-size: 13px;')
        self.value = QLabel('—')
        self.value.setStyleSheet('font-size: 34px; font-weight: 600;')
        self.note = QLabel('')
        self.note.setStyleSheet(f'color: {MUTED.name()}; font-size: 12px;')
        lay.addWidget(cap)
        lay.addWidget(self.value)
        lay.addWidget(self.note)

    def set(self, value: str, note: str = ''):
        self.value.setText(value)
        self.note.setText(note)


class NotesPanel(QWidget):
    """Окно «Ноты сейчас»: все звучащие ноты, в том числе мелодия. Можно вынести в отдельное окно."""

    toggle_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName('notes_root')
        self.detached = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.card = Card()
        outer.addWidget(self.card)
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel('Ноты сейчас')
        title.setStyleSheet('font-size: 18px; font-weight: 600;')
        self.btn = QPushButton('Отдельное окно')
        self.btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn.clicked.connect(self.toggle_requested.emit)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.btn)
        lay.addLayout(head)
        sub = QLabel('Всё, что звучит в этот момент, вместе с мелодией и проходящими нотами.')
        sub.setWordWrap(True)
        sub.setStyleSheet(f'color: {MUTED.name()}; font-size: 12px;')
        lay.addWidget(sub)
        self.chips = NoteChips()
        lay.addWidget(self.chips)
        self.keys = ChromaKeys()
        lay.addWidget(self.keys, 1)
        self.legend = QLabel('Цветные ноты входят в аккорд гармонии. Серые не входят — чаще всего это мелодия '
                             'или проходящие ноты, их не нужно принимать за гармонию.')
        self.legend.setWordWrap(True)
        self.legend.setStyleSheet(f'color: {MUTED.name()}; font-size: 12px;')
        lay.addWidget(self.legend)

    def paintEvent(self, _):
        if self.isWindow():
            p = QPainter(self)
            p.fillRect(self.rect(), BG)

    def closeEvent(self, e):
        if self.detached:
            e.ignore()
            self.toggle_requested.emit()
        else:
            super().closeEvent(e)

    def update_notes(self, chroma, tones: set, color: QColor, flat):
        names = names_for(flat)
        items = [(names[pc], s, pc in tones) for pc, s in sounding_notes(chroma)]
        self.chips.set_items(items, color)
        self.keys.set_state(chroma, tones, color, flat)


class LoaderSignals(QObject):
    progress = Signal(float, str)
    done = Signal(object, object, str)
    failed = Signal(str)


STYLE = f"""
QWidget {{ color: {TEXT.name()}; font-family: '{FONT}', 'Segoe UI'; font-size: 13px; }}
QMainWindow, #root {{ background: {BG.name()}; }}
QPushButton {{ background: #232840; border: 1px solid {LINE.name()}; border-radius: 8px; padding: 7px 14px; }}
QPushButton:hover {{ background: #2c3252; }}
QPushButton:disabled {{ color: #5a627c; }}
QPushButton#primary {{ background: #6d7dff; border: none; color: #0e1020; font-weight: 600; padding: 8px 16px; }}
QPushButton#primary:hover {{ background: #8794ff; }}
QPushButton#seg {{ background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0;
    padding: 8px 4px; margin-right: 18px; color: {MUTED.name()}; font-size: 15px; }}
QPushButton#seg:checked {{ color: {TEXT.name()}; border-bottom: 2px solid #8794ff; }}
QComboBox {{ background: #1d2130; border: 1px solid {LINE.name()}; border-radius: 8px; padding: 6px 10px; min-height: 22px; }}
QComboBox QAbstractItemView {{ background: #1d2130; selection-background-color: #343b5e; border: 1px solid {LINE.name()}; }}
QSlider::groove:horizontal {{ height: 5px; background: #232840; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: #7f93ff; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {TEXT.name()}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #343b5e; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
"""


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName('root')
        self.setWindowTitle('ChordEar — аккорды, тональность и темп')
        self.resize(1240, 840)
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)

        self.mode = 'live'
        self.capture: audio_io.LiveCapture | None = None
        self.devices: list = []
        self.analysis: Analysis | None = None
        self.player: audio_io.Player | None = None
        self.file_name = ''
        self._cancel = False
        self._loading = False
        self._dragging_slider = False
        self._cells_key = None
        self._cell_t0: list = []
        self._last_cur = -1
        self._big_key = None
        self.sig = LoaderSignals()
        self.sig.progress.connect(self._on_progress)
        self.sig.done.connect(self._on_loaded)
        self.sig.failed.connect(self._on_failed)

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 16, 26, 14)
        root.setSpacing(10)

        # переключатель режимов
        tabs = QHBoxLayout()
        self.btn_live = QPushButton('Слушать звук')
        self.btn_file = QPushButton('Разобрать файл')
        self.btn_stems = QPushButton('Дорожки и MIDI')
        for b in (self.btn_live, self.btn_file, self.btn_stems):
            b.setObjectName('seg')
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.clicked.connect(lambda: self.set_mode('live'))
        self.btn_file.clicked.connect(lambda: self.set_mode('file'))
        self.btn_stems.clicked.connect(lambda: self.set_mode('stems'))
        tabs.addWidget(self.btn_live)
        tabs.addWidget(self.btn_file)
        tabs.addWidget(self.btn_stems)
        tabs.addStretch(1)
        root.addLayout(tabs)
        chords_page = QWidget()
        cl = QVBoxLayout(chords_page)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)

        # управление: слушать
        self.live_bar = QWidget()
        lb = QHBoxLayout(self.live_bar)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.setSpacing(10)
        self.cmb_dev = QComboBox()
        self.cmb_dev.setMinimumWidth(330)
        self.btn_start = QPushButton('Слушать')
        self.btn_start.setObjectName('primary')
        self.btn_start.clicked.connect(self.toggle_live)
        self.cmb_lag = QComboBox()
        for name, _ in LAG_CHOICES:
            self.cmb_lag.addItem(name)
        self.cmb_lag.setCurrentIndex(1)
        self.cmb_lag.currentIndexChanged.connect(self._settings_changed)
        lb.addWidget(self.btn_start)
        lb.addWidget(self.cmb_dev, 1)
        lb.addWidget(QLabel('Отклик'))
        lb.addWidget(self.cmb_lag)

        # управление: файл
        self.file_bar = QWidget()
        fb = QHBoxLayout(self.file_bar)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(10)
        self.btn_open = QPushButton('Открыть файл…')
        self.btn_open.setObjectName('primary')
        self.btn_open.clicked.connect(self.open_file_dialog)
        self.btn_play = QPushButton('▶')
        self.btn_play.setFixedWidth(48)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.toggle_play)
        self.lbl_time = QLabel('0:00')
        self.lbl_time.setFixedWidth(40)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setEnabled(False)
        self.slider.sliderPressed.connect(lambda: setattr(self, '_dragging_slider', True))
        self.slider.sliderReleased.connect(self._slider_released)
        self.lbl_total = QLabel('0:00')
        self.lbl_total.setFixedWidth(40)
        self.vol = QSlider(Qt.Orientation.Horizontal)
        self.vol.setRange(0, 100)
        self.vol.setValue(90)
        self.vol.setFixedWidth(90)
        self.vol.valueChanged.connect(lambda v: setattr(self.player, 'volume', v / 100) if self.player else None)
        fb.addWidget(self.btn_open)
        fb.addWidget(self.btn_play)
        fb.addWidget(self.lbl_time)
        fb.addWidget(self.slider, 1)
        fb.addWidget(self.lbl_total)
        fb.addWidget(QLabel('Громкость'))
        fb.addWidget(self.vol)
        cl.addWidget(self.live_bar)
        cl.addWidget(self.file_bar)

        # строка с темпом, тональностью и набором аккордов
        info = QHBoxLayout()
        info.setSpacing(46)
        self.blk_tempo = InfoBlock('Темп, ударов в минуту')
        self.blk_key = InfoBlock('Тональность')
        info.addWidget(self.blk_tempo)
        info.addWidget(self.blk_key)
        info.addStretch(1)
        vocab_box = QVBoxLayout()
        vocab_box.setSpacing(4)
        cap = QLabel('Аккорды в гармонии')
        cap.setStyleSheet(f'color: {MUTED.name()}; font-size: 13px;')
        self.cmb_vocab = QComboBox()
        for lv, name in Vocabulary.LEVELS.items():
            self.cmb_vocab.addItem(name, lv)
        self.cmb_vocab.currentIndexChanged.connect(self._settings_changed)
        vocab_box.addWidget(cap)
        vocab_box.addWidget(self.cmb_vocab)
        vocab_box.addStretch(1)
        info.addLayout(vocab_box)
        cl.addLayout(info)

        # центр: «Гармония» + «Ноты сейчас»
        center = QHBoxLayout()
        center.setSpacing(18)
        self.harmony = Card(glow=True)
        hl = QVBoxLayout(self.harmony)
        hl.setContentsMargins(22, 14, 8, 12)
        hl.setSpacing(6)
        title_row = QHBoxLayout()
        t = QLabel('Гармония')
        t.setStyleSheet('font-size: 18px; font-weight: 600;')
        title_row.addWidget(t)
        self.lbl_loop = QLabel('')
        self.lbl_loop.setStyleSheet(f'color: {MUTED.name()}; font-size: 13px;')
        title_row.addSpacing(14)
        title_row.addWidget(self.lbl_loop, 1)
        hl.addLayout(title_row)
        now_row = QHBoxLayout()
        self.lbl_chord = QLabel('—')
        self.lbl_chord.setMinimumWidth(250)
        self.lbl_next = QLabel('')
        self.lbl_next.setStyleSheet(f'color: {MUTED.name()}; font-size: 16px;')
        self.lbl_next.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        now_row.addWidget(self.lbl_chord)
        now_row.addStretch(1)
        now_row.addWidget(self.lbl_next)
        now_row.addSpacing(14)
        hl.addLayout(now_row)
        self.chart = ProgressionChart()
        self.chart.seek_requested.connect(self._seek)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.chart)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        hl.addWidget(self.scroll, 1)
        center.addWidget(self.harmony, 3)

        self.notes = NotesPanel()
        self.notes.setMinimumWidth(400)
        self.notes.setMaximumWidth(460)
        self.notes.toggle_requested.connect(self._toggle_notes_window)
        self.notes_slot = QVBoxLayout()
        self.notes_slot.setContentsMargins(0, 0, 0, 0)
        self.notes_slot.addWidget(self.notes)
        center.addLayout(self.notes_slot, 2)
        cl.addLayout(center, 1)
        self.stack = QStackedWidget()
        self.stack.addWidget(chords_page)
        self.stems = StemsPage(lambda m: self.status.setText(m))
        self.stack.addWidget(self.stems)
        root.addWidget(self.stack, 1)

        foot = QHBoxLayout()
        self.status = QLabel('')
        self.status.setStyleSheet(f'color: {MUTED.name()};')
        self.level = LevelBar()
        self.level.setFixedWidth(160)
        foot.addWidget(self.status, 1)
        foot.addWidget(self.level)
        root.addLayout(foot)

        self._set_big_chord('—', QColor('#8a93ad'))
        self._fill_devices()
        self.set_mode('live')
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    # ------------------------------------------------------------- отдельное окно нот
    def _toggle_notes_window(self):
        n = self.notes
        if not n.detached:
            self.notes_slot.removeWidget(n)
            n.setParent(None)
            n.detached = True
            n.setStyleSheet(STYLE)
            n.setMinimumWidth(360)
            n.setMaximumWidth(16777215)
            n.setWindowTitle('ChordEar — ноты сейчас')
            n.resize(420, 560)
            n.btn.setText('Вернуть в окно')
            n.show()
        else:
            n.detached = False
            n.hide()
            n.setStyleSheet('')
            n.setMinimumWidth(400)
            n.setMaximumWidth(460)
            n.btn.setText('Отдельное окно')
            self.notes_slot.addWidget(n)
            n.show()

    # ------------------------------------------------------------- режимы
    def set_mode(self, mode: str):
        self.mode = mode
        self.btn_live.setChecked(mode == 'live')
        self.btn_file.setChecked(mode == 'file')
        self.btn_stems.setChecked(mode == 'stems')
        self.stack.setCurrentIndex(1 if mode == 'stems' else 0)
        if mode == 'stems':
            self._stop_live()
            if self.player and self.player.playing:
                self.player.playing = False
                self.btn_play.setText('▶')
            self.status.setText('Дорожки: ударные, бас, мелодия и голос. Колесо мыши — прокрутка, Ctrl+колесо — масштаб, Shift+колесо — по высоте.')
            return
        self.stems.pause()
        self.live_bar.setVisible(mode == 'live')
        self.file_bar.setVisible(mode == 'file')
        self._cells_key = None
        self._last_cur = -1
        self.chart.set_cells([], mode == 'file')
        self.chart.played_dim = mode == 'file'
        self.lbl_loop.setText('')
        self.lbl_next.setText('')
        if mode == 'live':
            if self.player and self.player.playing:
                self.player.playing = False
                self.btn_play.setText('▶')
            self.status.setText('Лучше всего «Системный звук»: берёт то, что играет в Windows, без шума микрофона.')
            if not self.capture:
                self._set_big_chord('—', QColor('#8a93ad'))
        else:
            self._stop_live()
            self.status.setText('Файл разбирается целиком заранее: аккорды совпадают со звуком, видна вся прогрессия.')
            if not self.analysis:
                self._set_big_chord('—', QColor('#8a93ad'))

    def _fill_devices(self):
        self.cmb_dev.clear()
        if not audio_io.AUDIO_AVAILABLE:
            self.cmb_dev.addItem('Захват звука доступен только в Windows')
            self.btn_start.setEnabled(False)
            return
        try:
            self.devices = audio_io.list_capture_devices()
        except Exception as e:
            self.devices = []
            self.status.setText(f'Не удалось получить список устройств: {e}')
        for d in self.devices:
            self.cmb_dev.addItem(d['name'])
        if not self.devices:
            self.cmb_dev.addItem('Нет доступных устройств')
            self.btn_start.setEnabled(False)

    def _settings_changed(self):
        level = self.cmb_vocab.currentData()
        lag = LAG_CHOICES[self.cmb_lag.currentIndex()][1]
        if self.capture:
            self.capture.analyzer.configure(level=level, lag=lag)
            self._cells_key = None
        if self.analysis:
            self.analysis.decode(level)
            self._cells_key = None

    # ------------------------------------------------------------- live
    def toggle_live(self):
        if self.capture:
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self):
        if not self.devices:
            return
        dev = self.devices[max(0, self.cmb_dev.currentIndex())]
        level = self.cmb_vocab.currentData()
        lag = LAG_CHOICES[self.cmb_lag.currentIndex()][1]
        try:
            cap = audio_io.LiveCapture(dev, lambda sr: LiveAnalyzer(sr, level=level, lag=lag))
            cap.start()
        except Exception as e:
            QMessageBox.warning(self, 'ChordEar', f'Не удалось начать захват звука:\n{e}')
            return
        self.capture = cap
        self._cells_key = None
        self.btn_start.setText('Остановить')
        self.cmb_dev.setEnabled(False)
        self.status.setText('Слушаю. Тональность и темп уточняются первые 10–15 секунд.')

    def _stop_live(self):
        if self.capture:
            self.capture.stop()
            self.capture = None
        self.btn_start.setText('Слушать')
        self.cmb_dev.setEnabled(True)
        self.level.set_level(-90)

    # ------------------------------------------------------------- файл
    def open_file_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Выберите трек', '', 'Аудио (*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.wma *.opus *.mp4 *.mkv *.webm);;Все файлы (*)')
        if path:
            self.load_file(path)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            if self.mode == 'stems':
                self.stems.open_file(urls[0].toLocalFile())
                return
            self.set_mode('file')
            self.load_file(urls[0].toLocalFile())

    def load_file(self, path: str):
        if self._loading:
            return
        if not audio_io.AUDIO_AVAILABLE:
            QMessageBox.information(self, 'ChordEar', 'Воспроизведение доступно только в Windows.')
            return
        self._loading = True
        self._cancel = False
        if self.player:
            self.player.close()
            self.player = None
        self.analysis = None
        self._cells_key = None
        self.chart.set_cells([], True)
        self.file_name = os.path.basename(path)
        self.btn_open.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.slider.setEnabled(False)
        self._set_big_chord('…', QColor('#8a93ad'))
        self.lbl_next.setText(self.file_name)
        level = self.cmb_vocab.currentData()

        def work():
            try:
                self.sig.progress.emit(0.01, 'Читаю файл…')
                data, rate = audio_io.load_audio_file(path)
                a = analyze_audio(data, rate, level, progress=lambda f, m='': self.sig.progress.emit(f, m),
                                  cancelled=lambda: self._cancel)
                self.sig.progress.emit(0.97, 'Готовлю воспроизведение…')
                out_rate = audio_io.default_output_rate()
                pdata = audio_io.resample_stereo(data, rate, out_rate)
                self.sig.done.emit(a, (pdata, out_rate), path)
            except Cancelled:
                self.sig.failed.emit('')
            except Exception as e:
                self.sig.failed.emit(str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, f: float, msg: str):
        self.status.setText(f'{msg}  {int(f * 100)}%')

    def _on_failed(self, msg: str):
        self._loading = False
        self.btn_open.setEnabled(True)
        self._set_big_chord('—', QColor('#8a93ad'))
        self.lbl_next.setText('')
        if msg:
            QMessageBox.warning(self, 'ChordEar', f'Не получилось открыть файл:\n{msg}')

    def _on_loaded(self, analysis, pdata, path):
        self._loading = False
        self.btn_open.setEnabled(True)
        self.analysis = analysis
        self._cells_key = None
        try:
            self.player = audio_io.Player(pdata[0], pdata[1])
            self.player.volume = self.vol.value() / 100
            self.player.open()
        except Exception as e:
            self.player = None
            QMessageBox.warning(self, 'ChordEar', f'Не удалось открыть устройство вывода звука:\n{e}')
            return
        self.btn_play.setEnabled(True)
        self.slider.setEnabled(True)
        self.lbl_total.setText(fmt_time(analysis.duration))
        self.status.setText(f'{self.file_name} — разбор готов. Клик по аккорду в прогрессии перематывает трек.')
        self.player.toggle()
        self.btn_play.setText('⏸')

    def toggle_play(self):
        if self.player:
            self.player.toggle()
            self.btn_play.setText('⏸' if self.player.playing else '▶')

    def _slider_released(self):
        self._dragging_slider = False
        if self.player and self.analysis:
            self.player.seek(self.slider.value() / 1000 * self.analysis.duration)

    def _seek(self, t: float):
        if self.mode == 'file' and self.player:
            self.player.seek(t)

    def keyPressEvent(self, e):
        if self.mode == 'file' and self.player:
            if e.key() == Qt.Key.Key_Space:
                self.toggle_play()
                return
            if e.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                d = 5 if e.key() == Qt.Key.Key_Right else -5
                self.player.seek(self.player.position() + d)
                return
        super().keyPressEvent(e)

    # ------------------------------------------------------------- обновление экрана
    def _set_big_chord(self, text: str, color: QColor):
        key = (text, color.name())
        if key == self._big_key:
            return
        self._big_key = key
        size = 92 if len(text) <= 3 else (72 if len(text) <= 5 else 54)
        self.lbl_chord.setStyleSheet(f'font-size: {size}px; font-weight: 600; color: {lerp_color(TEXT, color, 0.45).name()};')
        self.lbl_chord.setText(text)

    def _tick(self):
        if self.mode == 'stems':
            return
        self.harmony.tick()
        if self.mode == 'live':
            self._tick_live()
        else:
            self._tick_file()
        self.harmony.update()

    def _show_chord(self, vocab, state, flat, notes_chroma):
        """Обновляет большой аккорд, свечение и окно нот. Возвращает цвет аккорда."""
        if state is None or state >= vocab.K:
            col = chord_color(-1, False)
            self._set_big_chord('N.C.', col)
            self.harmony.target = col
            self.notes.update_notes(notes_chroma, set(), col, flat)
            return col
        col = chord_color(vocab.root(state), vocab.is_minor(state))
        self._set_big_chord(vocab.label(state, flat), col)
        self.harmony.target = col
        tones = {int(i) for i in np.nonzero(vocab.pcs[state])[0]}
        self.notes.update_notes(notes_chroma, tones, col, flat)
        return col

    def _follow(self, cur: int):
        if cur != self._last_cur and cur >= 0:
            self._last_cur = cur
            r = self.chart.cell_rect(cur)
            self.scroll.ensureVisible(int(r.center().x()), int(r.center().y()), 10, int(r.height() * 0.9))

    @staticmethod
    def _loop_text(vocab, loop, flat):
        if not loop:
            return ''
        return 'Повторяется:  ' + '  –  '.join(vocab.label(s, flat) for s in loop)

    def _tick_live(self):
        if not self.capture:
            return
        s = self.capture.analyzer.snapshot()
        vocab, flat = s['vocab'], s['flat']
        segs = s['segs']
        key = (len(segs), segs[-1][2] if segs else None, id(vocab), flat)
        if key != self._cells_key:
            self._cells_key = key
            cells = []
            for i, (t0, t1, st) in enumerate(segs):
                if st >= vocab.K and (t1 - t0) < 1.0 and i < len(segs) - 1:
                    continue
                cells.append((t0, vocab.label(st, flat), vocab.root(st), vocab.is_minor(st)))
            self.chart.set_cells(cells, False)
            self.lbl_loop.setText(self._loop_text(vocab, s['loop'], flat))
        cur = len(self.chart.cells) - 1
        self.chart.set_current(cur)
        self._follow(cur)
        self._show_chord(vocab, s['state'], flat, s['chroma'])
        self.lbl_next.setText('')
        self.level.set_level(s['level_db'])
        self._show_tempo_key(s['tempo'], s['key'], s['warm'])
        cents = s['tuning_cents']
        if abs(cents) >= 12:
            self.status.setText(f'Строй трека отличается от стандартного на {cents:+.0f} цент — учтён автоматически.')
        if self.capture.error:
            self.status.setText('Ошибка обработки: ' + self.capture.error)

    def _tick_file(self):
        a, pl = self.analysis, self.player
        if not a or not pl:
            return
        vocab, flat = a.vocab, a.flat
        key = (id(a), id(vocab), flat)
        if key != self._cells_key:
            self._cells_key = key
            cells = []
            for t0, t1, st in a.segments:
                if st >= vocab.K and (t1 - t0) < 1.0:
                    continue
                cells.append((t0, vocab.label(st, flat), vocab.root(st), vocab.is_minor(st)))
            self._cell_t0 = [c[0] for c in cells]
            self.chart.set_cells(cells, True)
            self.lbl_loop.setText(self._loop_text(vocab, a.loop(), flat))
        t = pl.position()
        if not self._dragging_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(int(t / max(a.duration, 1e-6) * 1000))
            self.slider.blockSignals(False)
        self.lbl_time.setText(fmt_time(t))
        if not pl.playing:
            self.btn_play.setText('▶')
        cur = max(0, bisect_right(self._cell_t0, t) - 1) if self._cell_t0 else -1
        self.chart.set_current(cur)
        self._follow(cur)
        state, (t0, t1), nxt = a.state_at(t)
        idx = min(int(t / a.hop_sec), len(a.notes) - 1)
        self._show_chord(vocab, state, flat, a.notes[idx])
        if nxt and nxt[2] < vocab.K:
            self.lbl_next.setText(f'Дальше: {vocab.label(nxt[2], flat)} через {max(0.0, nxt[0] - t):.1f} с')
        else:
            self.lbl_next.setText('')
        self._show_tempo_key((a.tempo, a.tempo_conf) if a.tempo else None, a.key, False)
        self.level.set_level(-90 if not pl.playing else -20)

    def _show_tempo_key(self, tempo, key, warm):
        if tempo:
            bpm, conf = tempo
            self.blk_tempo.set(f'{bpm:.1f}', '' if conf > 0.2 else 'темп нечёткий — мало ритма')
        else:
            self.blk_tempo.set('—', 'определяю…' if self.mode == 'live' else 'не удалось определить')
        if key:
            tonic, mode, conf = key
            rt, rm = relative_key(tonic, mode)
            self.blk_key.set(key_label(tonic, mode),
                             f'{key_label_ru(tonic, mode)} · параллельная {key_label(rt, rm)}')
        else:
            self.blk_key.set('—', 'определяю…' if warm else '')

    def closeEvent(self, e):
        self._cancel = True
        self._stop_live()
        self.stems.shutdown()
        if self.player:
            self.player.close()
        self.notes.detached = False
        self.notes.close()
        super().closeEvent(e)


def run():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
