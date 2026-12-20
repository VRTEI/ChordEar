"""Разделение на дорожки: MDX-Net (kuielab) через ONNX Runtime — без PyTorch.

Модель выдаёт одну дорожку (бас / ударные / голос / остальное). Обработка как в UVR:
STFT 6144/1024, куски по dim_t кадров, обрезка краёв, склейка.
"""
from __future__ import annotations

import numpy as np

N_FFT = 6144
HOP = 1024
SR = 44100


class MDXModel:
    def __init__(self, path: str, threads: int = 0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        shape = self.sess.get_inputs()[0].shape
        self.name = self.sess.get_inputs()[0].name
        self.dim_f, self.dim_t = int(shape[2]), int(shape[3])
        self.chunk = HOP * (self.dim_t - 1)
        self.trim = N_FFT // 2
        self.gen = self.chunk - 2 * self.trim
        self.window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
        self.n_bins = N_FFT // 2 + 1

    # -- STFT / ISTFT (как torch.stft(center=True, reflect))
    def _stft(self, x: np.ndarray) -> np.ndarray:
        """x (B,2,chunk) -> (B,4,dim_f,dim_t)"""
        B = x.shape[0]
        xs = x.reshape(-1, x.shape[-1])
        xp = np.pad(xs, ((0, 0), (N_FFT // 2, N_FFT // 2)), mode='reflect')
        T = (xp.shape[1] - N_FFT) // HOP + 1
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(T)[:, None]
        frames = xp[:, idx] * self.window                      # (B*2, T, n_fft)
        spec = np.fft.rfft(frames, axis=-1)                    # (B*2, T, bins)
        spec = np.transpose(spec, (0, 2, 1))                   # (B*2, bins, T)
        ri = np.stack([spec.real, spec.imag], axis=1)          # (B*2, 2, bins, T)
        ri = ri.reshape(B, 4, self.n_bins, T)
        return ri[:, :, :self.dim_f].astype(np.float32)

    def _istft(self, y: np.ndarray) -> np.ndarray:
        B, _, _, T = y.shape
        full = np.zeros((B, 4, self.n_bins, T), np.float32)
        full[:, :, :self.dim_f] = y
        full = full.reshape(B * 2, 2, self.n_bins, T)
        spec = full[:, 0] + 1j * full[:, 1]                    # (B*2, bins, T)
        frames = np.fft.irfft(np.transpose(spec, (0, 2, 1)), n=N_FFT, axis=-1) * self.window  # (B*2,T,n_fft)
        L = N_FFT + HOP * (T - 1)
        out = np.zeros((B * 2, L), np.float32)
        norm = np.zeros(L, np.float32)
        w2 = self.window ** 2
        for t in range(T):
            s = t * HOP
            out[:, s:s + N_FFT] += frames[:, t]
            norm[s:s + N_FFT] += w2
        out = out / np.maximum(norm, 1e-8)
        out = out[:, N_FFT // 2:L - N_FFT // 2]
        return out.reshape(B, 2, -1)

    def separate(self, mix: np.ndarray, progress=None, cancelled=None, batch: int = 1) -> np.ndarray:
        """mix (n, 2) float32 @44100 -> дорожка (n, 2)."""
        x = mix.T.astype(np.float32)
        n = x.shape[1]
        pad = self.gen + self.trim - (n % self.gen)
        m = np.concatenate([np.zeros((2, self.trim), np.float32), x, np.zeros((2, pad), np.float32)], axis=1)
        nch = m.shape[1] // self.gen
        outs = []
        for b0 in range(0, nch, batch):
            if cancelled and cancelled():
                raise RuntimeError('cancelled')
            idx = range(b0, min(nch, b0 + batch))
            chunks = np.stack([m[:, i * self.gen:i * self.gen + self.chunk] for i in idx])
            short = self.chunk - chunks.shape[-1]
            if short > 0:
                chunks = np.pad(chunks, ((0, 0), (0, 0), (0, short)))
            spec = self._stft(chunks)
            spec[:, :, :3, :] = 0.0
            pred = self.sess.run(None, {self.name: spec})[0]
            wav = self._istft(pred)
            outs.append(wav[:, :, self.trim:-self.trim])
            if progress:
                progress(min(1.0, (b0 + len(idx)) / nch))
        res = np.concatenate([o.transpose(1, 0, 2).reshape(2, -1) for o in outs], axis=1)
        return res[:, :n].T.copy()
