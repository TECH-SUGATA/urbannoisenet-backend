"""Audio features, shared by training (train_model.py) and serving (main.py).

One source of truth prevents "train/serve skew", where a model is trained on one feature recipe and
served with another. The recipe's name is stored in model_meta.json, so old and new models both work.

  mfcc40-mean  the original 40 averaged MFCCs (kept so the current model keeps working)
  rich-v2      286 features: log-mel, MFCC and delta statistics, spectral contrast, chroma, centroid,
               bandwidth, roll-off, flatness, zero-crossing rate and energy. The clip is first scaled
               to a fixed loudness, so a quiet and a loud recording of the same sound look alike.
"""
import numpy as np
import librosa

SR, N_FFT, HOP = 22050, 2048, 512
V1, V2 = "mfcc40-mean", "rich-v2"


def _stats(m: np.ndarray) -> np.ndarray:
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def _prep(y: np.ndarray) -> np.ndarray:
    y = librosa.util.fix_length(y, size=max(len(y), 4 * N_FFT))     # very short clips are zero-padded
    rms = float(np.sqrt(np.mean(y ** 2)))
    return y * (0.1 / rms) if rms > 1e-6 else y


def extract(y: np.ndarray, sr: int = SR, version: str = V1) -> np.ndarray:
    if version == V1:
        return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    if version != V2:
        raise ValueError(f"Unknown feature version: {version}")
    y = _prep(y)
    power = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    mag = np.sqrt(power)
    logmel = librosa.power_to_db(librosa.feature.melspectrogram(S=power, sr=sr, n_mels=64))
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=40)
    scalars = np.vstack([
        librosa.feature.spectral_centroid(S=mag, sr=sr),
        librosa.feature.spectral_bandwidth(S=mag, sr=sr),
        librosa.feature.spectral_rolloff(S=mag, sr=sr),
        librosa.feature.spectral_flatness(S=mag),
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP),
        librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP),
    ])
    parts = [_stats(logmel), _stats(mfcc), _stats(librosa.feature.delta(mfcc[:20])),
             _stats(librosa.feature.spectral_contrast(S=mag, sr=sr)),
             librosa.feature.chroma_stft(S=power, sr=sr).mean(axis=1), _stats(scalars)]
    return np.nan_to_num(np.concatenate(parts).astype(np.float32))


# ---------- windows, augmentation and confidence calibration (shared by training and serving) ----------
def window_slices(n: int, sr: int = SR, win: float = 2.0, hop: float = 1.0) -> list[tuple[int, int]]:
    """Overlapping windows over a clip of n samples. A short clip (or win <= 0) gives one window."""
    size = int(win * sr)
    if win <= 0 or n <= size:
        return [(0, n)]
    starts = list(range(0, n - size + 1, max(1, int(hop * sr))))
    if starts[-1] + size < n:
        starts.append(n - size)
    return [(s, s + size) for s in starts]


def augment(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add white or pink background noise at a random 8-25 dB signal-to-noise ratio (phone and street realism)."""
    spec = np.fft.rfft(rng.standard_normal(len(y)))
    if rng.random() < 0.5:                       # pink noise: power falls off as 1/f
        f = np.arange(len(spec), dtype=float)
        f[0] = 1.0
        spec = spec / np.sqrt(f)
    noise = np.fft.irfft(spec, len(y))
    noise *= np.sqrt(np.mean(y ** 2) + 1e-12) / (np.sqrt(np.mean(noise ** 2)) + 1e-12) / 10 ** (rng.uniform(8, 25) / 20)
    return (y + noise).astype(np.float32)


def calibrate(p: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature scaling: T > 1 softens over-confident probabilities, T < 1 sharpens. Never changes the winner."""
    q = np.power(np.clip(p, 1e-9, 1.0), 1.0 / max(temperature, 1e-3))
    return q / q.sum(axis=-1, keepdims=True)
