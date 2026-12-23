"""Loudness measurement from a short clip.

Reports A-weighted levels (what noise rules and sound-level meters use), not a plain RMS:
  LAeq  average level over the clip
  LAmax loudest 125 ms ("fast") moment
  L10   level exceeded 10% of the time (typical loud events)
  L90   level exceeded 90% of the time (background level)

Values are in dBFS (relative to digital full scale). Add a microphone offset to turn them into
estimated dB SPL. That offset is device specific, so results are only as good as the calibration.
"""
import numpy as np
import librosa

N_FFT, HOP = 2048, 512
SILENCE_DBFS = -70.0   # quieter than this is treated as "no sound"


def _db(power: float) -> float:
    return 10.0 * float(np.log10(max(power, 1e-12)))


def a_weighted_levels(y: np.ndarray, sr: int) -> dict:
    spec = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    weights = 10.0 ** (librosa.A_weighting(freqs, min_db=-80.0) / 10.0)
    frame_power = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0] ** 2
    share = (spec * weights[:, None]).sum(axis=0) / np.maximum(spec.sum(axis=0), 1e-20)
    n = min(len(frame_power), share.size)
    pa = frame_power[:n] * share[:n]                      # A-weighted power per frame
    fast = max(1, int(round(0.125 * sr / HOP)))           # frames in 125 ms
    fast_pa = np.convolve(pa, np.ones(fast) / fast, mode="valid") if n >= fast else pa
    frame_db = 10.0 * np.log10(np.maximum(pa, 1e-12))
    step = max(1, int(round(0.25 * sr / HOP)))            # one value per quarter second, for the level graph
    timeline = [round(_db(float(np.mean(pa[k:k + step]))), 1) for k in range(0, n, step) if n - k >= step // 2]
    return {
        "timeline": timeline,
        "laeq": _db(float(np.mean(pa))),
        "lamax": _db(float(np.max(fast_pa))),
        "l10": float(np.percentile(frame_db, 90)),
        "l90": float(np.percentile(frame_db, 10)),
    }
