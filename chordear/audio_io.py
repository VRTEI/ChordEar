"""Звук: захват системного звука Windows (WASAPI loopback), микрофон, декодирование файлов, плеер."""
from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from math import gcd

import numpy as np
from scipy.signal import resample_poly

try:
    import pyaudiowpatch as pyaudio
except Exception:  # не Windows или библиотека не установлена
    pyaudio = None

from .dsp import Decimator
from .engine import LiveAnalyzer

AUDIO_AVAILABLE = pyaudio is not None


# ------------------------------------------------------------ устройства
def list_capture_devices() -> list[dict]:
    """Системный звук (loopback) и микрофоны WASAPI. Системный звук по умолчанию — первым."""
    if pyaudio is None:
        return []
    out = []
    p = pyaudio.PyAudio()
    try:
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        try:
            default_lb = p.get_default_wasapi_loopback()['index']
        except Exception:
            default_lb = None
        for lb in p.get_loopback_device_info_generator():
            out.append(dict(index=lb['index'], rate=int(lb['defaultSampleRate']),
                            channels=int(lb['maxInputChannels']), loopback=True,
                            default=(lb['index'] == default_lb),
                            name=f"Системный звук: {lb['name'].replace(' [Loopback]', '')}"))
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d['hostApi'] == wasapi['index'] and d['maxInputChannels'] > 0 and not d.get('isLoopbackDevice', False):
                out.append(dict(index=d['index'], rate=int(d['defaultSampleRate']),
                                channels=int(d['maxInputChannels']), loopback=False, default=False,
                                name=f"Микрофон: {d['name']}"))
    finally:
        p.terminate()
    out.sort(key=lambda d: (not d['default'], not d['loopback']))
    return out


class LiveCapture:
    """Захват -> понижение частоты -> LiveAnalyzer в отдельном потоке."""

    def __init__(self, device: dict, analyzer_factory):
        self.dev = device
        self.q: queue.Queue = queue.Queue(maxsize=400)
        self.dec = Decimator(device['rate'])
        self.analyzer: LiveAnalyzer = analyzer_factory(self.dec.sr)
        self._stop = threading.Event()
        self._thread = None
        self._p = None
        self._stream = None
        self.error: str | None = None
        self.last_data = time.time()

    def start(self):
        d = self.dev
        ch = max(1, d['channels'])
        self._p = pyaudio.PyAudio()

        def cb(in_data, frame_count, time_info, status):
            a = np.frombuffer(in_data, dtype=np.float32)
            if ch > 1:
                a = a.reshape(-1, ch).mean(axis=1)
            try:
                self.q.put_nowait(a)
            except queue.Full:
                pass
            return (None, pyaudio.paContinue)

        self._stream = self._p.open(format=pyaudio.paFloat32, channels=ch, rate=d['rate'],
                                    frames_per_buffer=1024, input=True,
                                    input_device_index=d['index'], stream_callback=cb)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last = time.time()
        while not self._stop.is_set():
            try:
                a = self.q.get(timeout=0.15)
            except queue.Empty:
                # в тишине Windows не присылает данные — продолжаем время «тишиной»
                now = time.time()
                n = int((now - last) * self.dec.sr)
                if n > 0 and now - self.last_data > 0.4:
                    self.analyzer.feed(np.zeros(n, np.float32))
                    last = now
                continue
            try:
                self.analyzer.feed(self.dec.process(a))
            except Exception as e:  # не роняем поток из-за одного блока
                self.error = str(e)
            self.last_data = last = time.time()

    def stop(self):
        self._stop.set()
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._p is not None:
                self._p.terminate()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# ------------------------------------------------------------ файлы
def _ffmpeg_decode(path: str):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    flags = 0x08000000 if sys.platform == 'win32' else 0   # без чёрного окна
    cmd = [exe, '-v', 'error', '-i', path, '-vn', '-f', 'f32le', '-acodec', 'pcm_f32le',
           '-ac', '2', '-ar', '44100', '-']
    r = subprocess.run(cmd, capture_output=True, creationflags=flags)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError('Не удалось декодировать файл: ' + r.stderr.decode('utf-8', 'ignore')[-200:])
    data = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2)
    return data, 44100


def load_audio_file(path: str):
    """-> (данные (n, ch) float32, частота). WAV/FLAC/OGG/MP3 напрямую, остальное через ffmpeg."""
    try:
        import soundfile as sf
        data, rate = sf.read(path, dtype='float32', always_2d=True)
        if len(data):
            return data, int(rate)
    except Exception:
        pass
    return _ffmpeg_decode(path)


def default_output_rate() -> int:
    if pyaudio is None:
        return 44100
    p = pyaudio.PyAudio()
    try:
        return int(p.get_default_wasapi_device(d_out=True)['defaultSampleRate'])
    except Exception:
        try:
            return int(p.get_default_output_device_info()['defaultSampleRate'])
        except Exception:
            return 44100
    finally:
        p.terminate()


def resample_stereo(data: np.ndarray, rate_in: int, rate_out: int) -> np.ndarray:
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if rate_in != rate_out:
        g = gcd(rate_in, rate_out)
        data = resample_poly(data, rate_out // g, rate_in // g, axis=0).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


class Player:
    """Воспроизведение подготовленного стерео-буфера; позиция считается по числу отданных кадров."""

    def __init__(self, data: np.ndarray, rate: int):
        self.data = data
        self.rate = rate
        self.pos = 0
        self.playing = False
        self.volume = 0.9
        self._p = None
        self._stream = None
        self.latency = 0.0

    @property
    def duration(self) -> float:
        return len(self.data) / self.rate

    def open(self):
        self._p = pyaudio.PyAudio()
        try:
            dev = self._p.get_default_wasapi_device(d_out=True)
        except Exception:
            dev = self._p.get_default_output_device_info()

        def cb(in_data, frame_count, time_info, status):
            n = frame_count
            if self.playing:
                chunk = self.data[self.pos:self.pos + n]
                if len(chunk) < n:
                    chunk = np.vstack([chunk, np.zeros((n - len(chunk), 2), np.float32)])
                    self.playing = False
                self.pos = min(self.pos + n, len(self.data))
                out = chunk * self.volume
            else:
                out = np.zeros((n, 2), np.float32)
            return (out.astype(np.float32).tobytes(), pyaudio.paContinue)

        self._stream = self._p.open(format=pyaudio.paFloat32, channels=2, rate=self.rate, output=True,
                                    output_device_index=dev['index'], frames_per_buffer=1024,
                                    stream_callback=cb)
        try:
            self.latency = float(self._stream.get_output_latency())
        except Exception:
            self.latency = 0.0

    def position(self) -> float:
        return max(0.0, self.pos / self.rate - (self.latency if self.playing else 0.0))

    def seek(self, t: float):
        self.pos = int(np.clip(t, 0, self.duration) * self.rate)

    def toggle(self):
        if not self.playing and self.pos >= len(self.data) - 1:
            self.pos = 0
        self.playing = not self.playing

    def close(self):
        self.playing = False
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._p is not None:
                self._p.terminate()
        except Exception:
            pass
