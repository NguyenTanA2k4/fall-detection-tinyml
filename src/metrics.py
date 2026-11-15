"""Chi so danh gia cho bai toan mat can bang."""
import numpy as np

EPS = 1e-9


def window_metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sens = tp / (tp + fn + EPS)
    spec = tn / (tn + fp + EPS)
    prec = tp / (tp + fp + EPS)
    f1 = 2 * prec * sens / (prec + sens + EPS)
    mcc_den = np.sqrt(float(tp+fp) * (tp+fn) * (tn+fp) * (tn+fn)) + EPS
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": sens, "specificity": spec,
            "precision": prec, "f1": f1,
            "mcc": (tp*tn - fp*fn) / mcc_den}


def event_metrics(y_true, y_pred, trial_id):
    """Mot lan thu duoc coi la phat hien dung neu co it nhat 1 cua so duong."""
    det = miss = false_trial = 0
    for t in np.unique(trial_id):
        m = trial_id == t
        has = bool(y_true[m].any())
        fired = bool(y_pred[m].any())
        if has and fired:
            det += 1
        elif has:
            miss += 1
        elif fired:
            false_trial += 1
    return {"detected": det, "missed": miss, "false_trials": false_trial,
            "event_sensitivity": det / max(det + miss, 1)}

def event_metrics_v2(y_true, y_pred, trial_id, win_start, win_len, fs,
                     delta_s=1.0, refractory_s=5.0):
    """
    Danh gia muc su kien theo dung dinh nghia cua giao thuc:
      - Mot su kien nga duoc coi la PHAT HIEN neu co it nhat mot cua so
        duoc du doan duong ma tam cua so nam trong khoang +-delta_s
        quanh vung su kien that.
      - Cac canh bao sai cach nhau duoi refractory_s giay duoc gop
        thanh MOT canh bao, mo phong dung cach thiet bi hoat dong.

    Tra ve: recall va precision o muc su kien, so canh bao sai,
            va tong thoi luong ghi hinh de quy doi ra moi gio.
    """
    delta = int(delta_s * fs)
    refrac = int(refractory_s * fs)
    half = win_len // 2

    detected = missed = 0
    total_fa = 0
    total_samples = 0

    for t in np.unique(trial_id):
        m = trial_id == t
        centers = win_start[m] + half
        yt, yp = y_true[m], y_pred[m]

        if len(centers) == 0:
            continue
        total_samples += int(centers.max() - centers.min()) + win_len

        pos_centers = centers[yt == 1]
        pred_centers = np.sort(centers[yp == 1])

        if len(pos_centers) > 0:
            lo, hi = pos_centers.min() - delta, pos_centers.max() + delta
            in_region = (pred_centers >= lo) & (pred_centers <= hi)
            if in_region.any():
                detected += 1
            else:
                missed += 1
            fa_centers = pred_centers[~in_region]
        else:
            fa_centers = pred_centers

        # gop canh bao sai theo thoi gian tro
        if len(fa_centers):
            n_fa, last = 1, fa_centers[0]
            for c in fa_centers[1:]:
                if c - last > refrac:
                    n_fa += 1
                    last = c
            total_fa += n_fa

    n_events = detected + missed
    recall = detected / max(n_events, 1)
    precision = detected / max(detected + total_fa, 1)
    hours = total_samples / fs / 3600.0

    return {
        "event_recall": recall,
        "event_precision": precision,
        "event_f1": 2 * recall * precision / max(recall + precision, 1e-9),
        "detected": detected,
        "missed": missed,
        "false_alarms": total_fa,
        "recorded_hours": hours,
        "fa_per_hour": total_fa / max(hours, 1e-9),
    }

def false_alarms_per_day(fp, n_neg_windows, hop_seconds=1.0):
    hours = n_neg_windows * hop_seconds / 3600.0
    return fp / max(hours, EPS) * 24.0