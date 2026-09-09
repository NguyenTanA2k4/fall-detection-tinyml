"""Đọc và quy đổi dữ liệu SisFall."""
import re
from pathlib import Path
import numpy as np

# Hệ số quy đổi: (2 * Range) / 2^Resolution
ADXL345_SCALE = (2 * 16) / (2 ** 13)      # g/LSB
ITG3200_SCALE = (2 * 2000) / (2 ** 16)    # (deg/s)/LSB
MMA8451_SCALE = (2 * 8) / (2 ** 14)       # g/LSB

FS = 200  # Hz

FNAME_RE = re.compile(r'^([DF]\d{2})_(S[AE]\d{2})_(R\d{2})\.txt$', re.IGNORECASE)


def parse_filename(path):
    m = FNAME_RE.match(Path(path).name)
    if m is None:
        return None
    activity, subject, trial = m.groups()
    return {
        'activity': activity.upper(),
        'subject': subject.upper(),
        'trial': trial.upper(),
        'label': 1 if activity.upper().startswith('F') else 0,
        'group': 'young' if subject.upper().startswith('SA') else 'elderly',
    }


def read_trial(path, convert=True):
    """Trả về mảng (T, 9). convert=True thì quy đổi sang đơn vị vật lý."""
    rows = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            line = line.strip().rstrip(';').strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 9:
                continue
            try:
                rows.append([int(p) for p in parts])
            except ValueError:
                continue

    raw = np.asarray(rows, dtype=np.float32)
    if not convert:
        return raw

    out = np.empty_like(raw)
    out[:, 0:3] = raw[:, 0:3] * ADXL345_SCALE
    out[:, 3:6] = raw[:, 3:6] * ITG3200_SCALE
    out[:, 6:9] = raw[:, 6:9] * MMA8451_SCALE
    return out


def smv(acc):
    """Gia tốc tổng hợp."""
    return np.sqrt(np.sum(acc ** 2, axis=1))