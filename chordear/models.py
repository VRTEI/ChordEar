"""Загрузка моделей разделения дорожек (один раз, ~110 МБ) в папку пользователя."""
from __future__ import annotations

import os
import urllib.request

URL = 'https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{}.onnx'
STEM_MODELS = {
    'drums': ('kuielab_b_drums', 21930313),
    'bass': ('kuielab_b_bass', 29703204),
    'other': ('kuielab_b_other', 29703204),
    'vocals': ('kuielab_b_vocals', 29703204),
}


def models_dir() -> str:
    base = os.environ.get('LOCALAPPDATA') or os.path.join(os.path.expanduser('~'), '.local', 'share')
    d = os.path.join(base, 'ChordEar', 'models')
    os.makedirs(d, exist_ok=True)
    return d


def model_path(stem: str) -> str:
    return os.path.join(models_dir(), STEM_MODELS[stem][0] + '.onnx')


def is_ready(stem: str) -> bool:
    p = model_path(stem)
    return os.path.exists(p) and os.path.getsize(p) == STEM_MODELS[stem][1]


def ensure_model(stem: str, progress=None, cancelled=None) -> str:
    """Возвращает путь к модели, при необходимости скачивая её. progress(доля 0..1)."""
    path = model_path(stem)
    if is_ready(stem):
        return path
    name, size = STEM_MODELS[stem]
    tmp = path + '.part'
    req = urllib.request.Request(URL.format(name), headers={'User-Agent': 'ChordEar'})
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(tmp, 'wb') as f:
            total = int(r.headers.get('Content-Length') or size)
            got = 0
            while True:
                if cancelled and cancelled():
                    raise RuntimeError('cancelled')
                buf = r.read(1 << 18)
                if not buf:
                    break
                f.write(buf)
                got += len(buf)
                if progress:
                    progress(min(1.0, got / total))
        if os.path.getsize(tmp) != size:
            raise RuntimeError('Файл модели загружен не полностью, попробуйте ещё раз.')
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    return path
