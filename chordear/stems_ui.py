"""Вкладка «Дорожки и MIDI»: разделение на дорожки, пианоролл, сохранение MIDI и перетаскивание в DAW."""
from __future__ import annotations

import os
import tempfile
import threading

import numpy as np
from PySide6.QtCore import QMimeData, QObject, QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDrag, QFont, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QProgressBar, QPushButton, QScrollBar, QVBoxLayout, QWidget)

from . import audio_io, mdx, midi, models, notesproc, transcribe
from .engine import Analysis, Cancelled, analyze_audio
from .theme import BG, LINE, MUTED, PANEL, TEXT, fmt_time, font
from .notesproc import scale_pcs
from .theory import key_label, names_for

STEMS = [('bass', 'Бас', 'Bass'), ('other', 'Мелодия (инструменты)', 'Melody'),
         ('vocals', 'Голос', 'Vocals'), ('drums', 'Ударные', 'Drums')]
BLACK = {1, 3, 6, 8, 10}
DRUM_ROWS = {36: 0, 38: 1, 42: 2}
DRUM_NAMES = ['Бочка', 'Малый', 'Хэт']
GRIDS = [('Без квантования', 0.0), ('1/8', 0.5), ('1/16', 0.25), ('1/32', 0.125)]
NOTE_GREEN = QColor('#7edc6c')


def blend(a: QColor, b: QColor, k: float) -> QColor:
    return QColor(int(a.red() + (b.red() - a.red()) * k), int(a.green() + (b.green() - a.green()) * k),
                  int(a.blue() + (b.blue() - a.blue()) * k))


# ============================================================ пианоролл
class PianoRoll(QWidget):
    """Клавиши слева, ноты справа; подсветка тональности как «scale highlighting» в FL Studio."""

    seek_requested = Signal(float)
    view_changed = Signal()
    KW, RH = 82, 26

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(320)
        self.notes: list = []
        self.scale = None            # (тоника, лад)
        self.bpm = None
        self.phase = 0.0
        self.duration = 0.0
        self.flat = None
        self.drum = False
        self.pps = 80.0
        self.t0 = 0.0
        self.low = 40.0
        self.row_h = 16.0
        self.playhead = None

    # -- данные
    def set_notes(self, notes, scale, bpm, phase, duration, flat, drum=False, fit=True):
        self.notes, self.scale, self.bpm, self.phase = notes, scale, bpm, phase
        self.duration, self.flat, self.drum = duration, flat, drum
        if fit:
            self.fit_view()
        self.view_changed.emit()
        self.update()

    def rows(self) -> float:
        return (self.height() - self.RH) / self.row_h

    def fit_view(self):
        if self.drum:
            return
        if self.notes:
            ps = [n.pitch for n in self.notes]
            lo, hi = min(ps), max(ps)
            span = max(hi - lo + 6, 24)
            self.row_h = float(np.clip((self.height() - self.RH) / span, 11, 24))
            self.low = max(0.0, (lo + hi) / 2 - self.rows() / 2)
        else:
            self.low, self.row_h = 40.0, 16.0
        self.t0 = 0.0

    def view_seconds(self) -> float:
        return max(0.1, (self.width() - self.KW) / self.pps)

    def set_t0(self, t0: float):
        self.t0 = float(np.clip(t0, 0, max(0.0, self.duration - self.view_seconds() * 0.5)))
        self.update()

    def set_low(self, low: float):
        self.low = float(np.clip(low, 0, 127 - self.rows() + 1))
        self.update()

    def follow(self, t: float):
        v = self.view_seconds()
        if t > self.t0 + v * 0.88 or t < self.t0:
            self.t0 = max(0.0, t - v * 0.12)
            self.view_changed.emit()

    # -- события мыши
    def wheelEvent(self, e):
        dy = e.angleDelta().y()
        mods = e.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier:
            x = e.position().x()
            tm = self.t0 + (x - self.KW) / self.pps
            self.pps = float(np.clip(self.pps * 1.15 ** (dy / 120), 8, 700))
            self.t0 = max(0.0, tm - (x - self.KW) / self.pps)
        elif mods & Qt.KeyboardModifier.ShiftModifier and not self.drum:
            self.set_low(self.low + dy / 120 * 3)
        elif mods & Qt.KeyboardModifier.AltModifier and not self.drum:
            self.row_h = float(np.clip(self.row_h * 1.1 ** (dy / 120), 8, 34))
        else:
            self.set_t0(self.t0 - dy / 120 * self.view_seconds() * 0.12)
        self.view_changed.emit()
        self.update()

    def mousePressEvent(self, e):
        if e.position().x() >= self.KW:
            self.seek_requested.emit(max(0.0, self.t0 + (e.position().x() - self.KW) / self.pps))

    # -- рисование
    def _x(self, t):
        return self.KW + (t - self.t0) * self.pps

    def _y(self, pitch):
        return self.height() - (pitch - self.low + 1) * self.row_h

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        p.fillRect(self.rect(), BG)
        if self.drum:
            self._paint_drums(p, W, H)
        else:
            self._paint_roll(p, W, H)
        self._paint_ruler(p, W)
        if self.playhead is not None:
            x = self._x(self.playhead)
            if self.KW <= x <= W:
                p.setPen(QPen(TEXT, 2))
                p.drawLine(QPointF(x, 0), QPointF(x, H))

    def _grid_lines(self, p, W, top, bottom):
        t1 = self.t0 + self.view_seconds()
        if self.bpm:
            beat = 60.0 / self.bpm
            k0 = int(np.ceil((self.t0 - self.phase) / beat))
            k1 = int(np.floor((t1 - self.phase) / beat))
            for k in range(k0, k1 + 1):
                major = k % 4 == 0
                if not major and beat * self.pps < 14:
                    continue
                x = self._x(self.phase + k * beat)
                p.setPen(QPen(QColor('#454d70') if major else QColor('#2e3550'), 1))
                p.drawLine(QPointF(x, top), QPointF(x, bottom))
        else:
            for s in range(int(self.t0), int(t1) + 1):
                x = self._x(s)
                p.setPen(QPen(QColor('#2e3550'), 1))
                p.drawLine(QPointF(x, top), QPointF(x, bottom))

    def _paint_roll(self, p, W, H):
        sc = scale_pcs(*self.scale) if self.scale else None
        tonic = self.scale[0] if self.scale else None
        names = names_for(self.flat)
        top = self.RH
        p0 = int(np.floor(self.low)) - 1
        p1 = int(np.ceil(self.low + self.rows())) + 1
        for pitch in range(max(0, p0), min(127, p1) + 1):
            y = self._y(pitch)
            if y + self.row_h < top or y > H:
                continue
            pc = pitch % 12
            col = QColor('#1d2132') if pc in BLACK else QColor('#252a3d')
            if sc is not None:
                if pc == tonic:
                    col = blend(col, QColor('#6d7dff'), 0.28)
                elif pc in sc:
                    col = blend(col, QColor('#8794ff'), 0.10)
                else:
                    col = blend(col, BG, 0.45)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRect(QRectF(self.KW, y, W - self.KW, self.row_h))
            p.setPen(QPen(QColor('#3a4263') if pc == 0 else QColor('#1a1d2a'), 1))
            p.drawLine(QPointF(self.KW, y + self.row_h), QPointF(W, y + self.row_h))
            # клавиша
            white = pc not in BLACK
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#e9ecf5') if white else QColor('#222637'))
            kw = self.KW - 2 if white else (self.KW - 2) * 0.62
            p.drawRect(QRectF(0, y + 0.5, kw, self.row_h - 1))
            if pc == 0 or pc == tonic:
                lab = f'{names[pc]}{pitch // 12 - 1}'
                p.setFont(font(8, QFont.Weight.DemiBold))
                p.setPen(QColor('#3c4366') if white else TEXT)
                if pc == tonic and sc is not None:
                    p.setPen(QColor('#4656e0') if white else QColor('#aab4ff'))
                p.drawText(QRectF(0, y, self.KW - 8, self.row_h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lab)
        self._grid_lines(p, W, top, H)
        # ноты
        p.setClipRect(QRectF(self.KW, top, W - self.KW, H - top))
        for n in self.notes:
            x0, x1 = self._x(n.start), self._x(n.end)
            if x1 < self.KW or x0 > W:
                continue
            y = self._y(n.pitch)
            if y + self.row_h < top or y > H:
                continue
            r = QRectF(x0, y + 1, max(3.0, x1 - x0 - 1), self.row_h - 2)
            base = QColor('#f0a35e') if (n.out_of_key and n.pitch == n.raw_pitch and self.scale) else NOTE_GREEN
            col = blend(QColor('#16301a'), base, 0.45 + 0.55 * min(1.0, n.velocity / 127))
            p.setPen(QPen(blend(col, QColor('#ffffff'), 0.35), 1))
            p.setBrush(col)
            p.drawRoundedRect(r, 3, 3)
            if n.pitch != n.raw_pitch:      # нота была сдвинута к тональности
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor('#ffffff'), 1, Qt.PenStyle.DashLine))
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 3, 3)
            if r.width() > 30 and self.row_h >= 12:
                p.setPen(QColor('#10201a'))
                p.setFont(font(7, QFont.Weight.DemiBold))
                p.drawText(r.adjusted(4, 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           names[n.pitch % 12] + str(n.pitch // 12 - 1))
        p.setClipping(False)

    def _paint_drums(self, p, W, H):
        top = self.RH
        lane_h = (H - top) / 3
        for i, name in enumerate(DRUM_NAMES):
            y = top + i * lane_h
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#252a3d') if i % 2 == 0 else QColor('#1d2132'))
            p.drawRect(QRectF(self.KW, y, W - self.KW, lane_h))
            p.setBrush(QColor('#e9ecf5'))
            p.drawRect(QRectF(0, y + 1, self.KW - 2, lane_h - 2))
            p.setPen(QColor('#3c4366'))
            p.setFont(font(10, QFont.Weight.DemiBold))
            p.drawText(QRectF(0, y, self.KW - 10, lane_h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, name)
        self._grid_lines(p, W, top, H)
        p.setClipRect(QRectF(self.KW, top, W - self.KW, H - top))
        for n in self.notes:
            lane = DRUM_ROWS.get(n.pitch)
            if lane is None:
                continue
            x = self._x(n.start)
            if x < self.KW - 10 or x > W:
                continue
            y = top + lane * lane_h
            col = blend(QColor('#16301a'), NOTE_GREEN, 0.45 + 0.55 * min(1.0, n.velocity / 127))
            p.setPen(QPen(blend(col, QColor('#ffffff'), 0.35), 1))
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x, y + lane_h * 0.18, max(5.0, 0.07 * self.pps), lane_h * 0.64), 3, 3)
        p.setClipping(False)

    def _paint_ruler(self, p, W):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawRect(QRectF(0, 0, W, self.RH))
        p.setFont(font(8))
        step = 1
        for s in (1, 2, 5, 10, 15, 30, 60):
            step = s
            if s * self.pps >= 60:
                break
        t = int(self.t0 // step) * step
        while self._x(t) < W:
            x = self._x(t)
            if x >= self.KW:
                p.setPen(LINE)
                p.drawLine(QPointF(x, self.RH - 7), QPointF(x, self.RH))
                p.setPen(MUTED)
                p.drawText(QRectF(x + 3, 0, 60, self.RH - 4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, fmt_time(t))
            t += step
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawRect(QRectF(0, 0, self.KW, self.RH))


# ============================================================ перетаскивание MIDI
class DragButton(QPushButton):
    """Кнопка-источник: тянется как файл .mid (в FL Studio — на пианоролл, канал или плейлист)."""

    def __init__(self, text: str, make_file):
        super().__init__(text)
        self.make_file = make_file
        self._press = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mousePressEvent(self, e):
        self._press = e.position()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press is None or (e.position() - self._press).manhattanLength() < 12:
            return
        self._press = None
        path = self.make_file()
        if not path:
            return
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(path)])
        drag = QDrag(self)
        drag.setMimeData(md)
        drag.exec(Qt.DropAction.CopyAction)

    def mouseReleaseEvent(self, e):
        self._press = None
        super().mouseReleaseEvent(e)


class Signals(QObject):
    progress = Signal(float, str)
    loaded = Signal()
    stem_done = Signal(str)
    failed = Signal(str)


# ============================================================ страница
class StemsPage(QWidget):
    def __init__(self, status_cb):
        super().__init__()
        self.status_cb = status_cb
        self.sig = Signals()
        self.sig.progress.connect(self._on_progress)
        self.sig.loaded.connect(self._on_loaded)
        self.sig.stem_done.connect(self._on_stem_done)
        self.sig.failed.connect(self._on_failed)
        self.path = ''
        self.title = ''
        self.audio44: np.ndarray | None = None
        self.analysis: Analysis | None = None
        self.stems: dict = {}
        self.raw: dict = {}
        self.busy = False
        self._cancel = False
        self.players: dict = {}
        self.cur_player_key = None
        self.out_rate = 44100
        self._queue: list = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        self.btn_open = QPushButton('Открыть трек…')
        self.btn_open.setObjectName('primary')
        self.btn_open.clicked.connect(self.open_dialog)
        self.cmb_stem = QComboBox()
        for key, name, _ in STEMS:
            self.cmb_stem.addItem(name, key)
        self.cmb_stem.currentIndexChanged.connect(self._stem_changed)
        self.cmb_src = QComboBox()
        self.cmb_src.addItems(['Слушать оригинал', 'Слушать только эту дорожку'])
        self.cmb_src.currentIndexChanged.connect(self._source_changed)
        self.btn_play = QPushButton('▶')
        self.btn_play.setFixedWidth(48)
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.toggle_play)
        self.lbl_time = QLabel('0:00')
        row1.addWidget(self.btn_open)
        row1.addWidget(QLabel('Дорожка'))
        row1.addWidget(self.cmb_stem)
        row1.addSpacing(10)
        row1.addWidget(self.btn_play)
        row1.addWidget(self.lbl_time)
        row1.addWidget(self.cmb_src)
        row1.addStretch(1)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.chk_snap = QCheckBox('Привязать к тональности')
        self.chk_snap.setChecked(True)
        self.chk_snap.setToolTip('Ноты вне лада сдвигаются на ближайшую ноту тональности. Сдвинутые ноты обведены пунктиром.')
        self.chk_top = QCheckBox('Только верхний голос')
        self.chk_top.setToolTip('Для мелодии из инструментов: убрать аккорды, оставить верхнюю линию.')
        self.cmb_grid = QComboBox()
        for name, _ in GRIDS:
            self.cmb_grid.addItem(name)
        for w in (self.chk_snap, self.chk_top):
            w.stateChanged.connect(self._refresh_roll)
        self.cmb_grid.currentIndexChanged.connect(self._refresh_roll)
        self.lbl_info = QLabel('')
        self.lbl_info.setStyleSheet(f'color: {MUTED.name()};')
        row2.addWidget(self.chk_snap)
        row2.addWidget(self.chk_top)
        row2.addWidget(QLabel('Квантование'))
        row2.addWidget(self.cmb_grid)
        row2.addStretch(1)
        row2.addWidget(self.lbl_info)
        lay.addLayout(row2)

        grid = QGridLayout()
        grid.setSpacing(0)
        self.roll = PianoRoll()
        self.roll.view_changed.connect(self._sync_bars)
        self.roll.seek_requested.connect(self._seek)
        self.hbar = QScrollBar(Qt.Orientation.Horizontal)
        self.vbar = QScrollBar(Qt.Orientation.Vertical)
        self.hbar.valueChanged.connect(lambda v: self._bar_moved())
        self.vbar.valueChanged.connect(lambda v: self._bar_moved())
        grid.addWidget(self.roll, 0, 0)
        grid.addWidget(self.vbar, 0, 1)
        grid.addWidget(self.hbar, 1, 0)
        lay.addLayout(grid, 1)

        row3 = QHBoxLayout()
        row3.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setStyleSheet('QProgressBar{background:#1d2130;border:none;border-radius:3px;}'
                                    'QProgressBar::chunk{background:#7f93ff;border-radius:3px;}')
        self.lbl_state = QLabel('Откройте трек: он будет разделён на дорожки, и по выбранной построится пианоролл.')
        self.lbl_state.setStyleSheet(f'color: {MUTED.name()};')
        self.btn_all = QPushButton('Разобрать все дорожки')
        self.btn_all.clicked.connect(self.run_all)
        self.btn_save = QPushButton('Сохранить MIDI…')
        self.btn_save.clicked.connect(self.save_dialog)
        self.btn_save_all = QPushButton('Сохранить все дорожки…')
        self.btn_save_all.clicked.connect(self.save_all_dialog)
        self.btn_drag = DragButton('⠿  Перетащить в FL Studio', self._make_drag_file)
        self.btn_drag.setObjectName('primary')
        self.btn_drag.setToolTip('Зажмите и перетащите в окно FL Studio: на пианоролл, канал или плейлист.')
        for b in (self.btn_all, self.btn_save, self.btn_save_all, self.btn_drag):
            b.setEnabled(False)
        row3.addWidget(self.btn_all)
        row3.addStretch(1)
        row3.addWidget(self.btn_save)
        row3.addWidget(self.btn_save_all)
        row3.addWidget(self.btn_drag)
        lay.addLayout(row3)
        lay.addWidget(self.progress)
        lay.addWidget(self.lbl_state)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    # ------------------------------------------------------------ вспомогательное
    def _stem(self) -> str:
        return self.cmb_stem.currentData()

    def _stem_title(self, key: str, kind=1) -> str:
        return next(s[kind] for s in STEMS if s[0] == key)

    def _key(self):
        return self.analysis.key[:2] if self.analysis else None

    def _bpm(self):
        return self.analysis.tempo if self.analysis else None

    # ------------------------------------------------------------ загрузка трека
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Выберите трек', '', 'Аудио (*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.wma *.opus *.mp4 *.mkv *.webm);;Все файлы (*)')
        if path:
            self.open_file(path)

    def open_file(self, path: str):
        if self.busy:
            return
        self._busy(True)
        self._cancel = False
        self._close_players()
        self.path = path
        self.title = os.path.splitext(os.path.basename(path))[0]
        self.stems, self.raw, self.analysis, self.audio44 = {}, {}, None, None
        self.roll.set_notes([], None, None, 0.0, 0.0, None)
        self.btn_play.setEnabled(False)

        def work():
            try:
                self.sig.progress.emit(0.02, 'Читаю файл…')
                data, rate = audio_io.load_audio_file(path)
                a = analyze_audio(data, rate, 0, progress=lambda f, m='': self.sig.progress.emit(0.05 + 0.25 * f, m),
                                  cancelled=lambda: self._cancel)
                self.sig.progress.emit(0.32, 'Готовлю звук…')
                self.audio44 = audio_io.resample_stereo(data, rate, mdx.SR)
                self.out_rate = audio_io.default_output_rate()
                self.analysis = a
                self.sig.loaded.emit()
            except Cancelled:
                self.sig.failed.emit('')
            except Exception as e:
                self.sig.failed.emit(str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_loaded(self):
        a = self.analysis
        k = a.key
        tempo = f'{a.tempo:.1f}' if a.tempo else '—'
        self.lbl_info.setText(f'{key_label(k[0], k[1])}  ·  {tempo} BPM')
        self._busy(False)
        self.btn_play.setEnabled(audio_io.AUDIO_AVAILABLE)
        self._start_stem(self._stem())

    # ------------------------------------------------------------ разделение + распознавание
    def _start_stem(self, stem: str):
        if self.audio44 is None or self.busy:
            return
        if stem in self.raw:
            self._refresh_roll()
            return
        self._busy(True)
        self._cancel = False
        name = self._stem_title(stem, 1)

        def work():
            try:
                if not models.is_ready(stem):
                    self.sig.progress.emit(0.0, f'Первый запуск: загружаю модель «{name}» (до 30 МБ)…')
                    models.ensure_model(stem, lambda f: self.sig.progress.emit(f, f'Загружаю модель «{name}»…  {int(f * 100)}%'),
                                        lambda: self._cancel)
                if stem not in self.stems:
                    m = mdx.MDXModel(models.model_path(stem))
                    self.sig.progress.emit(0.0, f'Выделяю дорожку «{name}»…')
                    self.stems[stem] = m.separate(self.audio44, lambda f: self.sig.progress.emit(0.9 * f, f'Выделяю дорожку «{name}»…  {int(f * 100)}%'),
                                                  lambda: self._cancel)
                    del m
                self.sig.progress.emit(0.92, f'Распознаю ноты: {name}…')
                if stem == 'drums':
                    self.raw[stem] = transcribe.transcribe_drums(self.stems[stem], mdx.SR)
                else:
                    self.raw[stem] = transcribe.transcribe_stem(stem, self.stems[stem], mdx.SR)
                self.sig.stem_done.emit(stem)
            except Exception as e:
                self.sig.failed.emit('' if str(e) == 'cancelled' else self._friendly(e))

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _friendly(e: Exception) -> str:
        msg = str(e)
        if 'urlopen' in msg or 'Name or service' in msg or 'timed out' in msg or 'getaddrinfo' in msg:
            return ('Не удалось загрузить модель разделения. Нужен интернет (github.com) при первом запуске, '
                    'дальше модели хранятся на диске.\n' + msg)
        return msg

    def _on_stem_done(self, stem: str):
        self._busy(False)
        n = len(self.raw.get(stem, []))
        self.lbl_state.setText(f'Готово: «{self._stem_title(stem)}», нот: {n}.')
        if self._queue:
            self._start_stem(self._queue.pop(0))
            return
        self._refresh_roll()

    def run_all(self):
        self._queue = [k for k, _, _ in STEMS if k not in self.raw and k != self._stem()]
        if self._stem() not in self.raw:
            self._start_stem(self._stem())
        elif self._queue:
            self._start_stem(self._queue.pop(0))

    def _on_progress(self, f: float, msg: str):
        self.progress.setValue(int(f * 1000))
        self.lbl_state.setText(msg)

    def _on_failed(self, msg: str):
        self._queue = []
        self._busy(False)
        self.lbl_state.setText('Остановлено.' if not msg else 'Ошибка.')
        if msg:
            QMessageBox.warning(self, 'ChordEar', msg)

    def _busy(self, on: bool):
        self.busy = on
        for w in (self.btn_open, self.cmb_stem):
            w.setEnabled(not on)
        have = bool(self.raw) and not on
        for b in (self.btn_save, self.btn_save_all, self.btn_drag):
            b.setEnabled(have)
        self.btn_all.setEnabled(self.audio44 is not None and not on and len(self.raw) < len(STEMS))
        if not on:
            self.progress.setValue(0)

    # ------------------------------------------------------------ обработка нот для показа и экспорта
    def _chord_at(self):
        a = self.analysis
        if not a or not a.vocab:
            return None

        def f(t):
            s = a.state_at(t)[0]
            if s is None or s >= a.vocab.K:
                return None
            return {int(i) for i in np.nonzero(a.vocab.pcs[s])[0]}
        return f

    def display_notes(self, stem: str) -> list:
        notes = list(self.raw.get(stem, []))
        key = self._key()
        if stem == 'drums':
            pass
        else:
            if stem == 'other' and self.chk_top.isChecked():
                notes = notesproc.top_line(notes)
            if key:
                if self.chk_snap.isChecked():
                    notes = notesproc.snap_to_key(notes, key[0], key[1], self._chord_at())
                else:
                    notes = notesproc.mark_out_of_key(notes, key[0], key[1])
        grid = GRIDS[self.cmb_grid.currentIndex()][1]
        if grid and self._bpm():
            notes = notesproc.quantize(notes, self._bpm(), self.analysis.beat_phase, grid)
        return notes

    def _refresh_roll(self, *_):
        stem = self._stem()
        self.chk_top.setEnabled(stem == 'other')
        self.chk_snap.setEnabled(stem != 'drums')
        if self.analysis is None:
            return
        if stem not in self.raw:
            self.roll.set_notes([], self._key(), self._bpm(), self.analysis.beat_phase, self.analysis.duration,
                                self.analysis.flat, drum=stem == 'drums')
            return
        notes = self.display_notes(stem)
        self.roll.set_notes(notes, None if stem == 'drums' else self._key(), self._bpm(), self.analysis.beat_phase,
                            self.analysis.duration, self.analysis.flat, drum=stem == 'drums', fit=sender_is_stem(self))
        self._busy(self.busy)

    def _stem_changed(self):
        self._refresh_roll()
        if self.audio44 is not None and self._stem() not in self.raw:
            self._start_stem(self._stem())
        if self.cmb_src.currentIndex() == 1:
            self._source_changed()

    # ------------------------------------------------------------ MIDI
    def _tracks_for(self, stems):
        out = []
        chan = {'bass': 0, 'other': 1, 'vocals': 2, 'drums': 9}
        for s in stems:
            out.append({'name': self._stem_title(s, 2), 'notes': self.display_notes(s), 'channel': chan[s]})
        return out

    def _write(self, path, stems):
        key = self._key()
        midi.write_midi(path, self._tracks_for(stems), self._bpm() or 120.0, key)

    def _safe_title(self):
        return ''.join(c for c in self.title if c not in '\\/:*?"<>|').strip() or 'track'

    def save_dialog(self):
        stem = self._stem()
        if stem not in self.raw:
            return
        default = f'{self._safe_title()} - {self._stem_title(stem, 2)}.mid'
        path, _ = QFileDialog.getSaveFileName(self, 'Сохранить MIDI', default, 'MIDI (*.mid)')
        if path:
            self._write(path, [stem])
            self.status_cb(f'Сохранено: {path}')

    def save_all_dialog(self):
        have = [k for k, _, _ in STEMS if k in self.raw]
        if not have:
            return
        folder = QFileDialog.getExistingDirectory(self, 'Папка для MIDI-файлов')
        if not folder:
            return
        for s in have:
            self._write(os.path.join(folder, f'{self._safe_title()} - {self._stem_title(s, 2)}.mid'), [s])
        self._write(os.path.join(folder, f'{self._safe_title()} - All.mid'), have)
        self.status_cb(f'Сохранено файлов: {len(have) + 1} в {folder}')

    def _make_drag_file(self):
        stem = self._stem()
        if stem not in self.raw:
            return None
        d = os.path.join(tempfile.gettempdir(), 'ChordEar')
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f'{self._safe_title()} - {self._stem_title(stem, 2)}.mid')
        self._write(path, [stem])
        return path

    # ------------------------------------------------------------ воспроизведение
    def _play_key(self):
        return 'orig' if self.cmb_src.currentIndex() == 0 or self._stem() not in self.stems else self._stem()

    def _player(self, key):
        if key not in self.players:
            data = self.audio44 if key == 'orig' else self.stems[key]
            pl = audio_io.Player(audio_io.resample_stereo(data, mdx.SR, self.out_rate), self.out_rate)
            pl.open()
            self.players[key] = pl
        return self.players[key]

    def _close_players(self):
        for pl in self.players.values():
            pl.close()
        self.players, self.cur_player_key = {}, None

    def toggle_play(self):
        if not audio_io.AUDIO_AVAILABLE or self.audio44 is None:
            return
        key = self._play_key()
        pl = self._player(key)
        if self.cur_player_key and self.cur_player_key != key:
            old = self.players[self.cur_player_key]
            pl.seek(old.position())
            old.playing = False
        if self.cur_player_key is None and self.roll.playhead:
            pl.seek(self.roll.playhead)
        self.cur_player_key = key
        pl.toggle()
        self.btn_play.setText('⏸' if pl.playing else '▶')

    def _source_changed(self):
        if self.cur_player_key is None:
            return
        was = self.players[self.cur_player_key]
        playing = was.playing
        pos = was.position()
        was.playing = False
        key = self._play_key()
        pl = self._player(key)
        pl.seek(pos)
        pl.playing = playing
        self.cur_player_key = key

    def _seek(self, t: float):
        self.roll.playhead = t
        if self.cur_player_key:
            self.players[self.cur_player_key].seek(t)
        self.roll.update()

    def pause(self):
        for pl in self.players.values():
            pl.playing = False
        self.btn_play.setText('▶')

    def shutdown(self):
        self._cancel = True
        self._close_players()

    # ------------------------------------------------------------ полосы прокрутки
    def _sync_bars(self):
        r = self.roll
        self.hbar.blockSignals(True)
        self.vbar.blockSignals(True)
        self.hbar.setRange(0, int(max(0, r.duration - r.view_seconds() * 0.5) * 100))
        self.hbar.setPageStep(int(r.view_seconds() * 100))
        self.hbar.setValue(int(r.t0 * 100))
        self.vbar.setRange(0, 127)
        self.vbar.setPageStep(int(r.rows()))
        self.vbar.setValue(int(127 - r.low - r.rows()))
        self.vbar.setEnabled(not r.drum)
        self.hbar.blockSignals(False)
        self.vbar.blockSignals(False)

    def _bar_moved(self):
        self.roll.t0 = self.hbar.value() / 100.0
        if not self.roll.drum:
            self.roll.low = float(np.clip(127 - self.vbar.value() - self.roll.rows(), 0, 127))
        self.roll.update()

    def _tick(self):
        if self.cur_player_key and self.cur_player_key in self.players:
            pl = self.players[self.cur_player_key]
            t = pl.position()
            self.roll.playhead = t
            self.lbl_time.setText(fmt_time(t))
            if pl.playing:
                self.roll.follow(t)
            else:
                self.btn_play.setText('▶')
            self.roll.update()


def sender_is_stem(page) -> bool:
    """Вид пианоролла подгоняется под ноты только при смене дорожки/загрузке, не при переключении опций."""
    s = page.sender()
    return s is None or s is page.cmb_stem or s is page.sig
