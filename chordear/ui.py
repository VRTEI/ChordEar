"""Окно приложения ChordEar."""
from __future__ import annotations

import os
import sys
import threading

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

from . import audio_io
from .engine import Analysis, Cancelled, LiveAnalyzer, analyze_audio
from .theory import (SHARP, Vocabulary, key_label, key_label_ru, names_for, prefers_flats,
                     relative_key)

BG = QColor('#11131c')
PANEL = QColor('#181b27')
LINE = QColor('#2a2f42')
TEXT = QColor('#eceff7')
MUTED = QColor('#8a93ad')
FONT = 'Bahnschrift'

LAG_CHOICES = [('Быстро', 2), ('Сбалансированно', 4), ('Стабильно', 7)]


def chord_color(root: int, minor: bool) -> QColor:
    if root < 0:
        return QColor('#4a5068')
    hue = ((root * 7) % 12) * 30          # соседние по квинтовому кругу — соседние цвета
    c = QColor.fromHsv(hue, 150 if not minor else 125, 245 if not minor else 205)
    return c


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


# ----------------------------------------------------------------- виджеты
class ChromaKeys(QWidget):
    """12 столбиков — сила каждой ноты прямо сейчас; ноты текущего аккорда подсвечены."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(86)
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
        gap = 8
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
            p.setFont(font(9, QFont.Weight.DemiBold if on else QFont.Weight.Normal))
            p.drawText(QRectF(x - 4, bottom + 3, bw + 8, 16), Qt.AlignmentFlag.AlignCenter, names[i])


class ChordTimeline(QWidget):
    seek_requested = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(118)
        self.segments: list = []     # (t0, t1, label, root, minor)
        self.now = 0.0
        self.before, self.after = 24.0, 2.0
        self.clickable = False
        self.total = None

    def set_data(self, segments, now, before, after, clickable, total=None):
        self.segments, self.now = segments, now
        self.before, self.after, self.clickable, self.total = before, after, clickable, total
        self.update()

    def _x(self, t):
        return (t - (self.now - self.before)) / (self.before + self.after) * self.width()

    def mousePressEvent(self, e):
        if self.clickable and self.width() > 0:
            t = self.now - self.before + e.position().x() / self.width() * (self.before + self.after)
            hi = self.total if self.total else t
            self.seek_requested.emit(float(np.clip(t, 0, hi)))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        band_top, band_h = 8, h - 38
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawRoundedRect(QRectF(0, 0, w, h), 10, 10)
        t_lo, t_hi = self.now - self.before, self.now + self.after
        for (t0, t1, label, root, minor) in self.segments:
            if t1 < t_lo or t0 > t_hi:
                continue
            x0, x1 = max(0.0, self._x(t0)), min(float(w), self._x(t1))
            if x1 - x0 < 1:
                continue
            col = chord_color(root, minor)
            if root < 0:
                col = QColor('#2a2f42')
            r = QRectF(x0 + 1, band_top, max(1.0, x1 - x0 - 2), band_h)
            p.setBrush(col)
            p.drawRoundedRect(r, 6, 6)
            if r.width() > 26:
                p.setPen(QColor('#10121a') if root >= 0 else MUTED)
                p.setFont(font(13 if r.width() > 50 else 10, QFont.Weight.DemiBold))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
                p.setPen(Qt.PenStyle.NoPen)
        # шкала времени
        p.setFont(font(8))
        step = 4 if self.before + self.after > 20 else 2
        t = int(np.ceil(t_lo / step) * step)
        while t < t_hi:
            x = self._x(t)
            p.setPen(LINE)
            p.drawLine(QPointF(x, band_top + band_h + 3), QPointF(x, band_top + band_h + 8))
            if t >= 0:
                p.setPen(MUTED)
                p.drawText(QRectF(x - 24, band_top + band_h + 9, 48, 14), Qt.AlignmentFlag.AlignCenter, fmt_time(t))
            t += step
        # «сейчас»
        xn = self._x(self.now)
        p.setPen(QPen(TEXT, 2))
        p.drawLine(QPointF(xn, 2), QPointF(xn, band_top + band_h + 4))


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


class LoaderSignals(QObject):
    progress = Signal(float, str)
    done = Signal(object, object, str)
    failed = Signal(str)


# ----------------------------------------------------------------- окно
STYLE = f"""
QWidget {{ color: {TEXT.name()}; font-family: '{FONT}', 'Segoe UI'; font-size: 13px; }}
QMainWindow, #root {{ background: {BG.name()}; }}
QPushButton {{ background: #232840; border: 1px solid {LINE.name()}; border-radius: 8px; padding: 8px 16px; }}
QPushButton:hover {{ background: #2c3252; }}
QPushButton:disabled {{ color: #5a627c; }}
QPushButton#primary {{ background: #6d7dff; border: none; color: #0e1020; font-weight: 600; }}
QPushButton#primary:hover {{ background: #8794ff; }}
QPushButton#seg {{ background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0;
    padding: 8px 4px; margin-right: 18px; color: {MUTED.name()}; font-size: 15px; }}
QPushButton#seg:checked {{ color: {TEXT.name()}; border-bottom: 2px solid #8794ff; }}
QComboBox {{ background: #1d2130; border: 1px solid {LINE.name()}; border-radius: 8px; padding: 6px 10px; min-height: 22px; }}
QComboBox QAbstractItemView {{ background: #1d2130; selection-background-color: #343b5e; border: 1px solid {LINE.name()}; }}
QSlider::groove:horizontal {{ height: 5px; background: #232840; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: #7f93ff; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {TEXT.name()}; }}
QFrame#hair {{ background: {LINE.name()}; max-height: 1px; min-height: 1px; }}
"""


class Hero(QWidget):
    """Большой аккорд на фоне, подкрашенном его цветом."""

    def __init__(self):
        super().__init__()
        self.color = QColor('#4a5068')
        self.target = QColor('#4a5068')
        self.setMinimumHeight(230)
        self.text, self.sub, self.hint = 'Готов', '', ''

    def tick(self):
        self.color = lerp_color(self.color, self.target, 0.22)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(PANEL)
        p.drawRoundedRect(QRectF(0, 0, w, h), 14, 14)
        g = QRadialGradient(QPointF(w * 0.22, h * 0.38), w * 0.62)
        c0 = QColor(self.color)
        c0.setAlpha(95)
        c1 = QColor(self.color)
        c1.setAlpha(0)
        g.setColorAt(0, c0)
        g.setColorAt(1, c1)
        p.setBrush(g)
        p.drawRoundedRect(QRectF(0, 0, w, h), 14, 14)
        n = len(self.text)
        size = 120 if n <= 3 else (96 if n <= 5 else (76 if n <= 7 else 56))
        p.setPen(lerp_color(TEXT, self.color, 0.35))
        p.setFont(font(size, QFont.Weight.DemiBold))
        p.drawText(QRectF(34, 14, w - 60, h * 0.62), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text)
        p.setPen(TEXT)
        p.setFont(font(18))
        p.drawText(QRectF(38, h * 0.64, w - 60, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.sub)
        p.setPen(MUTED)
        p.setFont(font(13))
        p.drawText(QRectF(38, h * 0.64 + 32, w - 60, 24), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.hint)


class InfoBlock(QWidget):
    def __init__(self, caption: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.caption = QLabel(caption)
        self.caption.setStyleSheet(f'color: {MUTED.name()}; font-size: 13px;')
        self.value = QLabel('—')
        self.value.setStyleSheet('font-size: 38px; font-weight: 600;')
        self.note = QLabel('')
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f'color: {MUTED.name()}; font-size: 13px;')
        lay.addWidget(self.caption)
        lay.addWidget(self.value)
        lay.addWidget(self.note)

    def set(self, value: str, note: str = ''):
        self.value.setText(value)
        self.note.setText(note)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName('root')
        self.setWindowTitle('ChordEar — аккорды, тональность и темп')
        self.resize(1120, 760)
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
        self.sig = LoaderSignals()
        self.sig.progress.connect(self._on_progress)
        self.sig.done.connect(self._on_loaded)
        self.sig.failed.connect(self._on_failed)

        root = QVBoxLayout(self)
        root.setContentsMargins(26, 18, 26, 16)
        root.setSpacing(12)

        # переключатель режимов
        tabs = QHBoxLayout()
        self.btn_live = QPushButton('Слушать звук')
        self.btn_file = QPushButton('Разобрать файл')
        for b in (self.btn_live, self.btn_file):
            b.setObjectName('seg')
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_live.setChecked(True)
        self.btn_live.clicked.connect(lambda: self.set_mode('live'))
        self.btn_file.clicked.connect(lambda: self.set_mode('file'))
        tabs.addWidget(self.btn_live)
        tabs.addWidget(self.btn_file)
        tabs.addStretch(1)
        root.addLayout(tabs)

        # строка управления — режим «слушать»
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

        # строка управления — режим «файл»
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

        self.cmb_vocab = QComboBox()
        for lv, name in Vocabulary.LEVELS.items():
            self.cmb_vocab.addItem(name, lv)
        self.cmb_vocab.setCurrentIndex(1)
        self.cmb_vocab.currentIndexChanged.connect(self._settings_changed)

        root.addWidget(self.live_bar)
        root.addWidget(self.file_bar)

        # центр
        center = QHBoxLayout()
        center.setSpacing(26)
        left = QVBoxLayout()
        left.setSpacing(10)
        self.hero = Hero()
        self.keys = ChromaKeys()
        left.addWidget(self.hero, 1)
        left.addWidget(self.keys)
        center.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(14)
        self.blk_tempo = InfoBlock('Темп, ударов в минуту')
        self.blk_key = InfoBlock('Тональность')
        right.addWidget(self.blk_tempo)
        hair = QFrame()
        hair.setObjectName('hair')
        right.addWidget(hair)
        right.addWidget(self.blk_key)
        hair2 = QFrame()
        hair2.setObjectName('hair')
        right.addWidget(hair2)
        right.addWidget(QLabel('Набор аккордов'))
        right.addWidget(self.cmb_vocab)
        right.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(right)
        wrap.setFixedWidth(300)
        center.addWidget(wrap)
        root.addLayout(center, 1)

        self.timeline = ChordTimeline()
        self.timeline.seek_requested.connect(self._seek)
        root.addWidget(self.timeline)

        foot = QHBoxLayout()
        self.status = QLabel('')
        self.status.setStyleSheet(f'color: {MUTED.name()};')
        self.level = LevelBar()
        self.level.setFixedWidth(160)
        foot.addWidget(self.status, 1)
        foot.addWidget(self.level)
        root.addLayout(foot)

        self._fill_devices()
        self.set_mode('live')
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    # ------------------------------------------------------------- режимы
    def set_mode(self, mode: str):
        self.mode = mode
        self.btn_live.setChecked(mode == 'live')
        self.btn_file.setChecked(mode == 'file')
        self.live_bar.setVisible(mode == 'live')
        self.file_bar.setVisible(mode == 'file')
        if mode == 'live':
            if self.player and self.player.playing:
                self.player.playing = False
                self.btn_play.setText('▶')
            self.hero.text, self.hero.sub, self.hero.hint = ('Готов', '', 'Включите музыку и нажмите «Слушать»') \
                if not self.capture else (self.hero.text, self.hero.sub, self.hero.hint)
            self.status.setText('Лучше всего работает «Системный звук»: берёт то, что играет в Windows, без шума микрофона.')
        else:
            self._stop_live()
            if not self.analysis:
                self.hero.text, self.hero.sub, self.hero.hint = 'Файл', '', 'Нажмите «Открыть файл…» или перетащите трек в окно'
                self.status.setText('Файл разбирается целиком заранее — аккорды совпадают со звуком точно, видно и следующие.')
            self.timeline.set_data([], 0, 8, 16, True)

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
        if self.analysis:
            self.analysis.decode(level)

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
        self.btn_start.setText('Остановить')
        self.cmb_dev.setEnabled(False)
        self.status.setText('Слушаю. Тональность и темп уточняются первые секунд 10–15.')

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
        self.file_name = os.path.basename(path)
        self.btn_open.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.slider.setEnabled(False)
        self.hero.text, self.hero.sub, self.hero.hint = 'Анализ…', self.file_name, ''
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
        self.hero.hint = f'{msg}  {int(f * 100)}%'

    def _on_failed(self, msg: str):
        self._loading = False
        self.btn_open.setEnabled(True)
        self.hero.text, self.hero.sub, self.hero.hint = 'Файл', '', 'Нажмите «Открыть файл…»'
        if msg:
            QMessageBox.warning(self, 'ChordEar', f'Не получилось открыть файл:\n{msg}')

    def _on_loaded(self, analysis, pdata, path):
        self._loading = False
        self.btn_open.setEnabled(True)
        self.analysis = analysis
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
        self.status.setText(f'{self.file_name} — разбор готов. Нажмите ▶. Клик по шкале аккордов перематывает.')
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
    def _tick(self):
        self.hero.tick()
        if self.mode == 'live':
            self._tick_live()
        else:
            self._tick_file()
        self.hero.update()

    def _show_chord(self, vocab, state, flat, chroma):
        if state is None or state >= vocab.K:
            self.hero.text = 'N.C.'
            self.hero.sub = 'аккорда нет — тишина или шум'
            self.hero.target = chord_color(-1, False)
            self.keys.set_state(chroma, set(), chord_color(-1, False), flat)
            return None
        self.hero.text = vocab.label(state, flat)
        notes = vocab.notes(state, flat)
        self.hero.sub = '  ·  '.join(notes)
        root, minor = vocab.root(state), vocab.is_minor(state)
        col = chord_color(root, minor)
        self.hero.target = col
        tones = {int(i) for i in np.nonzero(vocab.pcs[state])[0]}
        self.keys.set_state(chroma, tones, col, flat)
        return col

    def _tick_live(self):
        if not self.capture:
            return
        s = self.capture.analyzer.snapshot()
        vocab, flat = s['vocab'], s['flat']
        self._show_chord(vocab, s['state'], flat, s['chroma'])
        self.hero.hint = ''
        segs = [(t0, t1, vocab.label(st, flat), vocab.root(st), vocab.is_minor(st)) for t0, t1, st in s['segs']]
        self.timeline.set_data(segs, s['now'], 24.0, 2.0, False)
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
        t = pl.position()
        if not self._dragging_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(int(t / max(a.duration, 1e-6) * 1000))
            self.slider.blockSignals(False)
        self.lbl_time.setText(fmt_time(t))
        if not pl.playing:
            self.btn_play.setText('▶')
        state, (t0, t1), nxt = a.state_at(t)
        vocab, flat = a.vocab, a.flat
        idx = min(int(t / a.hop_sec), len(a.chroma) - 1)
        ch = a.chroma[idx]
        self._show_chord(vocab, state, flat, ch / (ch.max() + 1e-9))
        if nxt:
            ns = nxt[2]
            self.hero.hint = f'Дальше: {vocab.label(ns, flat)} через {max(0.0, nxt[0] - t):.1f} с'
        else:
            self.hero.hint = ''
        segs = [(s0, s1, vocab.label(st, flat), vocab.root(st), vocab.is_minor(st)) for s0, s1, st in a.segments
                if s1 >= t - 9 and s0 <= t + 17]
        self.timeline.set_data(segs, t, 8.0, 16.0, True, a.duration)
        self._show_tempo_key((a.tempo, a.tempo_conf) if a.tempo else None, a.key, False)
        self.level.set_level(-90 if not pl.playing else -20)

    def _show_tempo_key(self, tempo, key, warm):
        if tempo:
            bpm, conf = tempo
            self.blk_tempo.set(f'{bpm:.1f}', '' if conf > 0.2 else 'темп нечёткий — в музыке мало ритма')
        else:
            self.blk_tempo.set('—', 'определяю…' if self.mode == 'live' else 'не удалось определить')
        if key:
            tonic, mode, conf = key
            rt, rm = relative_key(tonic, mode)
            self.blk_key.set(key_label(tonic, mode),
                             f'{key_label_ru(tonic, mode)}\nпараллельная: {key_label(rt, rm)} — те же ноты и аккорды')
        else:
            self.blk_key.set('—', 'определяю…' if warm else '')

    def closeEvent(self, e):
        self._cancel = True
        self._stop_live()
        if self.player:
            self.player.close()
        super().closeEvent(e)


def run():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
