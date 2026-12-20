"""Запись стандартного MIDI-файла (SMF, формат 1) без внешних библиотек."""
from __future__ import annotations

from .transcribe import Note

PPQ = 480
_SF_MAJOR = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _meta(delta: int, kind: int, data: bytes) -> bytes:
    return _vlq(delta) + bytes([0xFF, kind]) + _vlq(len(data)) + data


def _chunk(tag: bytes, body: bytes) -> bytes:
    return tag + len(body).to_bytes(4, 'big') + body


def key_signature(tonic: int, mode: str) -> bytes:
    major_pc = tonic if mode == 'major' else (tonic + 3) % 12
    return bytes([_SF_MAJOR[major_pc] & 0xFF, 0 if mode == 'major' else 1])


def write_midi(path: str, tracks: list[dict], bpm: float, key: tuple | None = None) -> None:
    """tracks: [{'name': str, 'notes': [Note], 'channel': int}]; время нот — в секундах от начала трека."""
    bpm = bpm if bpm and bpm > 20 else 120.0
    tick = lambda sec: max(0, int(round(sec * bpm / 60.0 * PPQ)))  # noqa: E731
    head = _chunk(b'MThd', (1).to_bytes(2, 'big') + (len(tracks) + 1).to_bytes(2, 'big') + PPQ.to_bytes(2, 'big'))
    t0 = _meta(0, 0x03, b'ChordEar')
    t0 += _meta(0, 0x51, int(round(60_000_000 / bpm)).to_bytes(3, 'big'))
    t0 += _meta(0, 0x58, bytes([4, 2, 24, 8]))
    if key:
        t0 += _meta(0, 0x59, key_signature(*key))
    t0 += _meta(0, 0x2F, b'')
    body = head + _chunk(b'MTrk', t0)
    for tr in tracks:
        ch = tr.get('channel', 0) & 0x0F
        ev = []
        for n in tr['notes']:
            s = tick(n.start)
            e = max(s + 1, tick(n.end))
            ev.append((s, 1, n.pitch, max(1, min(127, n.velocity))))
            ev.append((e, 0, n.pitch, 0))
        ev.sort(key=lambda x: (x[0], x[1]))          # на одном тике сначала выключаем
        data = _meta(0, 0x03, tr['name'].encode('utf-8', 'replace'))
        last = 0
        for t, on, pitch, vel in ev:
            data += _vlq(t - last) + bytes([(0x90 if on else 0x80) | ch, pitch & 0x7F, vel])
            last = t
        data += _meta(0, 0x2F, b'')
        body += _chunk(b'MTrk', data)
    with open(path, 'wb') as f:
        f.write(body)
