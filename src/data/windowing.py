"""Cat cua so va gan nhan cho SisFall."""
import numpy as np
from scipy.signal import decimate


def downsample(x, factor):
    """Ha tan so, co loc chong chong pho. factor=1 thi giu nguyen."""
    if factor <= 1:
        return x
    return decimate(x, factor, axis=0, ftype="fir", zero_phase=True).astype(np.float32)


def smv(acc):
    return np.sqrt(np.sum(acc ** 2, axis=1))


def window_indices(n, win_len, hop):
    return list(range(0, n - win_len + 1, hop))


def make_windows(acc, win_len, hop, is_fall, margin, fs):
    """
    acc      : (T, 3) da ha tan so
    is_fall  : file nay co phai file te nga khong
    margin   : so mau, ban kinh gan nhan duong quanh dinh SMV
    Tra ve: X (N, win_len, 3), y (N,), meta_pos (N,) vi tri bat dau
    """
    starts = window_indices(len(acc), win_len, hop)
    if not starts:
        return (np.empty((0, win_len, 3), np.float32),
                np.empty((0,), np.int64),
                np.empty((0,), np.int64))

    X = np.stack([acc[s:s + win_len] for s in starts]).astype(np.float32)
    y = np.zeros(len(starts), dtype=np.int64)

    if is_fall:
        peak = int(np.argmax(smv(acc)))
        for k, s in enumerate(starts):
            if abs(s + win_len // 2 - peak) <= margin:
                y[k] = 1

    return X, y, np.asarray(starts, dtype=np.int64)