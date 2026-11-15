"""
Chay cac thi nghiem con thieu o day du 23 vong LOSO.
Chay tuan tu theo thu tu uu tien, ghi nhat ky ra tep.
Neu dung giua chung, cac thi nghiem da xong van con nguyen ket qua.

    python run_overnight.py
    python run_overnight.py --only 1
"""
import subprocess, sys, time, argparse
from pathlib import Path
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("--only", type=int, default=None,
                help="chi chay mot thi nghiem theo so thu tu")
args = ap.parse_args()

LOG = Path("results/logs"); LOG.mkdir(parents=True, exist_ok=True)

JOBS = [
    ("1_phantang_dscnn_nho",
     [sys.executable, "run_cascade.py", "--folds", "23",
      "--tier1", "dscnn_nho", "--tier2_full"],
     "Phan tang, tang loc DS-CNN nho, 23 vong — so lieu chinh cho H1"),

    ("2_tia_r07",
     [sys.executable, "run_prune.py", "--folds", "23", "--ratio", "0.7"],
     "Tia theo bo loc ti le 0,7, 23 vong — diem Pareto tot nhat"),

    ("3_phantang_nguong",
     [sys.executable, "run_cascade.py", "--folds", "23",
      "--tier1", "nguong", "--tier2_full"],
     "Phan tang, tang loc nguong, 23 vong — doi chung"),

    ("4_quant_b2",
     [sys.executable, "run_quantize.py", "--model", "B2", "--folds", "23"],
     "Luong tu hoa B2, 23 vong"),

    ("5_quant_b1",
     [sys.executable, "run_quantize.py", "--model", "B1", "--folds", "23"],
     "Luong tu hoa B1, 23 vong"),
]

if args.only:
    JOBS = [JOBS[args.only - 1]]

t_all = time.time()
print(f"Bat dau luc {datetime.now():%H:%M:%S}, {len(JOBS)} thi nghiem\n")

for i, (name, cmd, desc) in enumerate(JOBS, 1):
    log_path = LOG / f"{name}.log"
    print("=" * 70)
    print(f"[{i}/{len(JOBS)}] {desc}")
    print(f"  Lenh    : {' '.join(cmd)}")
    print(f"  Nhat ky : {log_path}")
    print(f"  Bat dau : {datetime.now():%H:%M:%S}")
    print("=" * 70)

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="ignore") as f:
        f.write(f"# {desc}\n# {' '.join(cmd)}\n")
        f.write(f"# Bat dau: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
        f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode

    dt = time.time() - t0
    trang_thai = "XONG" if rc == 0 else f"LOI (ma {rc})"
    print(f"  {trang_thai} sau {dt/60:.1f} phut "
          f"| {datetime.now():%H:%M:%S}\n")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n# Ket thuc: {trang_thai}, {dt/60:.1f} phut\n")

print("=" * 70)
print(f"Tat ca xong sau {(time.time()-t_all)/3600:.2f} gio")
print(f"Nhat ky trong {LOG}")
print("=" * 70)