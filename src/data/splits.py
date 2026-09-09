"""Chia du lieu theo doi tuong. Chong ro ri."""
import numpy as np


def loso_folds(subject, prefix="SA"):
    """Sinh cac vong lap Leave-One-Subject-Out tren nhom co tien to chi dinh."""
    uniq = sorted({s for s in np.unique(subject) if s.startswith(prefix)})
    for held in uniq:
        test = subject == held
        train = np.isin(subject, [s for s in uniq if s != held])
        yield held, train, test


def pick_val_subjects(train_subject, n_val=3, seed=42):
    """Tach tap validation THEO DOI TUONG, khong theo cua so."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(np.unique(train_subject)))
    return set(rng.choice(uniq, size=min(n_val, len(uniq)), replace=False))


def grouped_kfold(subject, k=5, prefix="SA", seed=42):
    """Chia theo nhom doi tuong thanh k phan. Dung cho giai doan sang loc."""
    rng = np.random.default_rng(seed)
    uniq = sorted({s for s in np.unique(subject) if s.startswith(prefix)})
    perm = rng.permutation(uniq)
    folds = [set(perm[i::k]) for i in range(k)]
    for f in folds:
        test = np.isin(subject, list(f))
        train = np.isin(subject, [s for s in uniq if s not in f])
        yield sorted(f), train, test


# ---------- Kiem tra ro ri ----------

def assert_no_leakage(subject, train_mask, test_mask, trial_id=None, name=""):
    """
    Chay TRUOC moi lan huan luyen. Kiem tra 4 dieu kien.
    Sai bat ky dieu kien nao la dung chuong trinh ngay.
    """
    tr_s = set(np.unique(subject[train_mask]))
    te_s = set(np.unique(subject[test_mask]))

    overlap = tr_s & te_s
    if overlap:
        raise AssertionError(f"[{name}] RO RI DOI TUONG: {sorted(overlap)}")

    if trial_id is not None:
        tr_t = set(np.unique(trial_id[train_mask]))
        te_t = set(np.unique(trial_id[test_mask]))
        ov = tr_t & te_t
        if ov:
            raise AssertionError(
                f"[{name}] RO RI LAN THU: {len(ov)} lan thu nam o ca hai tap")

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise AssertionError(f"[{name}] Co tap rong")

    if (train_mask & test_mask).any():
        raise AssertionError(f"[{name}] Cua so nam o ca hai tap")

    return True


def check_positive_present(y, mask, name=""):
    """Canh bao neu tap khong co mau duong -> do nhay khong xac dinh."""
    n = int(y[mask].sum())
    if n == 0:
        print(f"  CANH BAO [{name}]: tap khong co mau duong nao, "
              f"do nhay se khong xac dinh")
        return False
    return True