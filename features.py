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
