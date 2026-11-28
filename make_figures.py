"""
Sinh toan bo hinh cho chuong 4 tu ket qua moi nhat.

Thay the ban cu. Thay doi chinh:
  - Dung ket qua 23 vong voi dinh nghia su kien chat (hau to _evv2)
  - Dung ket qua phan tang theo giao thuc da sua (cascade_v2_*)
  - Them 5 hinh moi: hai dinh nghia su kien, diem lam viec phan tang,
    duong cong Precision-Recall, doi chieu uoc luong voi do that,
    va bien danh doi

Chay:  python make_figures.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

R = Path("results")
F = Path("figures"); F.mkdir(exist_ok=True)

C = {"B0": "#7F7F7F", "B1": "#4472C4", "B2": "#ED7D31",
     "nguong": "#7F7F7F", "dscnn_nho": "#4472C4"}

# So do tren ESP32-S3, lay tu nhat ky trong results/esp32_measurements/
LATENCY_US = {"tang_loc": 1801, "B2": 3020, "B1": 8537}
ARENA_KB = {"tang_loc": 4.78, "B2": 7.00, "B1": 28.84}
ARENA_EST_KB = {"tang_loc": 12.44, "B2": 23.51, "B1": 85.66}
# So phep nhan cong tinh lai: ban cu 12016 / 24032 bo sot cac lop SeparableConv1D
MAC = {"tang_loc": 28816, "B2": 83232, "B1": 1074080}


def load(name, quiet=False):
    p = R / name
    if not p.exists():
        if not quiet:
            print(f"  [bo qua] khong tim thay {p}")
        return None
    return pd.read_csv(p)


def find_one(pattern):
    hits = sorted(glob.glob(str(R / pattern)))
    if not hits:
        print(f"  [bo qua] khong tim thay {pattern}")
        return None
    return pd.read_csv(hits[-1])


b0 = load("b0_loso.csv")
b1 = find_one("b1_bs256_s42_fixthr0.5_evv2_loso.csv")
b2 = find_one("b2_bs256_s42_fixthr0.5_evv2_loso.csv")
# Lan chay 2 (17/11/2026): cung lan huan luyen co ca moc B1 chay lien tuc
cas_d = find_one("cascade_v2_dscnn_nho_f23_s42_lan2.csv")
b1_cung_luot = find_one("cascade_v2_dscnn_nho_f23_s42_lan2_b1lientuc.csv")
cas_n = find_one("cascade_v2_nguong_f23_s42.csv")
cur_d = find_one("cascade_v2_dscnn_nho_f23_s42_lan2_curve.csv")
cur_n = find_one("cascade_v2_nguong_f23_s42_curve.csv")

# ============ HINH 1: hai muc danh gia xep hang nguoc nhau ============
if b1 is not None and b2 is not None:
    METRICS = [("event_recall", "Độ nhạy\nmức sự kiện"),
               ("event_precision", "Độ chính xác\nmức sự kiện"),
               ("sensitivity", "Độ nhạy\nmức cửa sổ"),
               ("precision", "Độ chính xác\nmức cửa sổ")]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(METRICS)); w = 0.36
    for i, (tag, df) in enumerate([("B1", b1), ("B2", b2)]):
        m = [df[k].mean() for k, _ in METRICS]
        e = [df[k].std() for k, _ in METRICS]
        bars = ax.bar(x + (i - 0.5) * w, m, w, yerr=e, capsize=3,
                      label=tag, color=C[tag])
        for b_, v, s_ in zip(bars, m, e):
            ax.text(b_.get_x() + b_.get_width() / 2, v + s_ + 0.02,
                    f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in METRICS])
    ax.set_ylim(0, 1.15); ax.set_ylabel("Giá trị")
    ax.set_title("B1 và B2 qua 23 vòng LOSO\n"
                 "Hai mức đánh giá xếp hạng hai mô hình ngược nhau")
    ax.legend(ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(F / "h1_sosanh_mohinh.png", dpi=160)
    plt.close(fig); print("  h1_sosanh_mohinh.png")

# ============ HINH 2: hai dinh nghia su kien ============
if b1 is not None and b2 is not None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    long_ = [b1.event_sens_old.mean(), b2.event_sens_old.mean()]
    strict = [b1.event_recall.mean(), b2.event_recall.mean()]
    x = np.arange(2); w = 0.34
    ax.bar(x - w/2, long_, w, label="Định nghĩa lỏng", color="#A5A5A5")
    ax.bar(x + w/2, strict, w, label="Định nghĩa chặt", color="#C00000")
    for i in range(2):
        ax.text(x[i] - w/2, long_[i] + 0.006, f"{long_[i]:.4f}",
                ha="center", fontsize=9)
        ax.text(x[i] + w/2, strict[i] + 0.006, f"{strict[i]:.4f}",
                ha="center", fontsize=9)
        ax.text(x[i] + w/2 + 0.06, (long_[i] + strict[i]) / 2,
                f"−{(long_[i]-strict[i])*100:.2f}\nđiểm", fontsize=8.5,
                va="center")
    ax.set_xticks(x); ax.set_xticklabels(["B1", "B2"])
    ax.set_ylim(0.88, 1.02); ax.set_ylabel("Độ nhạy mức sự kiện")
    ax.set_title("Định nghĩa lỏng cho hai mô hình CÙNG một con số\n"
                 "Định nghĩa chặt tách chúng ra rõ ràng")
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(F / "h2_hai_dinh_nghia.png", dpi=160)
    plt.close(fig); print("  h2_hai_dinh_nghia.png")

# ============ HINH 3: do nhay theo doi tuong ============
if all(v is not None for v in (b0, b1, b2)):
    subs = sorted(b1.subject)
    fig, ax = plt.subplots(figsize=(12, 5))
    for tag, df, mk in [("B0", b0, "o"), ("B1", b1, "s"), ("B2", b2, "^")]:
        v = df.set_index("subject").loc[subs, "sensitivity"].values
        ax.plot(range(len(subs)), v, marker=mk, ms=5, lw=1.2,
                label=tag, color=C[tag])
    i23 = subs.index("SA23")
    ax.axvspan(i23 - 0.4, i23 + 0.4, color="#FFC000", alpha=0.25)
    ax.annotate("SA23 — đối tượng khó nhất ở cả ba mô hình",
                xy=(i23, b0.set_index("subject").loc["SA23", "sensitivity"]),
                xytext=(i23 - 9.5, 0.45), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xticks(range(len(subs)))
    ax.set_xticklabels(subs, rotation=90, fontsize=8)
    ax.set_ylim(0.4, 1.03); ax.set_ylabel("Độ nhạy mức cửa sổ")
    ax.set_title("Độ nhạy theo từng đối tượng, giao thức LOSO")
    ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(F / "h3_donhay_theo_doituong.png", dpi=160)
    plt.close(fig); print("  h3_donhay_theo_doituong.png")

# ============ HINH 4 va 5: tia ============
RATIOS = [0.3, 0.5, 0.7, 0.85]
rows = []
for r in RATIOS:
    df = load(f"prune_r{r}_f3_s42.csv", quiet=True)
    if df is None:
        continue
    g = df.groupby("variant").mean(numeric_only=True)
    for v in ["goc", "tia_khong_cau_truc", "tia_co_cau_truc"]:
        if v in g.index:
            rows.append({"ratio": r, "variant": v, **g.loc[v].to_dict()})
pr = pd.DataFrame(rows)

if len(pr):
    base = pr[pr.variant == "goc"].mean(numeric_only=True)
    st = pr[pr.variant == "tia_co_cau_truc"].sort_values("ratio")
    xs = [0.0] + st.ratio.tolist()
    sens = [base.sensitivity] + st.sensitivity.tolist()
    prec = [base.precision] + st.precision.tolist()
    arena = [base.arena_kb] + st.arena_kb.tolist()
    params = [base.params] + st.params.tolist()

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax2 = ax.twinx()
    ax2.bar(xs, arena, width=0.055, alpha=0.18, color="#7F7F7F", zorder=1)
    ax2.set_ylabel("Vùng nhớ tensor (KB)")
    ax2.set_ylim(0, max(arena) * 1.35); ax2.grid(False)
    for x_, a_ in zip(xs, arena):
        ax2.text(x_, a_ + 2.5, f"{a_:.0f} KB", ha="center", fontsize=7.5,
                 color="#404040")
    ax.plot(xs, sens, "o-", color="#4472C4", ms=8, lw=2, label="Độ nhạy", zorder=3)
    ax.plot(xs, prec, "s--", color="#ED7D31", ms=8, lw=2, label="Precision", zorder=3)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xlabel("Tỉ lệ tỉa (0 = mô hình gốc)"); ax.set_ylabel("Giá trị")
    ax.set_ylim(0.6, 1.03); ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:g}\n{int(n_):,}\ntham số"
                        for v, n_ in zip(xs, params)], fontsize=8)
    ax.legend(loc="lower left")
    ax.set_title("Tỉa theo bộ lọc: độ nhạy giữ nguyên, precision suy giảm\n"
                 "Cột nền là vùng nhớ tensor")
    fig.tight_layout(); fig.savefig(F / "h4_duongcong_tia.png", dpi=160)
    plt.close(fig); print("  h4_duongcong_tia.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    COLS = [("params", "Số tham số"), ("size_kb", "Kích thước tệp (KB)"),
            ("arena_kb", "Vùng nhớ tensor (KB)")]
    x = np.arange(len(RATIOS)); w = 0.36
    for ax_, (col, name) in zip(axes, COLS):
        u = pr[pr.variant == "tia_khong_cau_truc"].sort_values("ratio")[col].values
        s_ = pr[pr.variant == "tia_co_cau_truc"].sort_values("ratio")[col].values
        ax_.bar(x - w/2, u, w, label="Tỉa theo phần tử", color="#C00000")
        ax_.bar(x + w/2, s_, w, label="Tỉa theo bộ lọc", color="#4472C4")
        ax_.axhline(base[col], color="black", ls="--", lw=1.1, label="Mô hình gốc")
        ax_.set_xticks(x); ax_.set_xticklabels([f"{r:g}" for r in RATIOS])
        ax_.set_xlabel("Tỉ lệ tỉa"); ax_.set_title(name)
    axes[0].set_ylabel("Giá trị"); axes[0].legend(fontsize=8, loc="center right")
    fig.suptitle("Tỉa theo phần tử không làm thay đổi bất kỳ chỉ số tài nguyên nào "
                 "(trùng với đường mô hình gốc)")
    fig.tight_layout(); fig.savefig(F / "h5_doichieu_hai_cach_tia.png", dpi=160)
    plt.close(fig); print("  h5_doichieu_hai_cach_tia.png")

# ============ HINH 6: luong tu hoa ============
q1 = find_one("quant_b1_f*_agg.csv"); q2 = find_one("quant_b2_f*_agg.csv")
if q1 is not None and q2 is not None:
    q1 = q1.set_index("variant"); q2 = q2.set_index("variant")
    V = ["fp32_tflite", "dynamic_int8", "full_int8"]
    LBL = ["FP32", "INT8 động", "INT8 toàn phần"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax_, (tag, q) in zip(axes, [("B1", q1), ("B2", q2)]):
        b_ = q.loc["fp32_tflite"]
        f_ = [q.loc[v, "size_kb"] / b_.size_kb * 100 for v in V]
        a_ = [q.loc[v, "arena_kb"] / b_.arena_kb * 100 for v in V]
        x = np.arange(len(V)); w = 0.36
        ax_.bar(x - w/2, f_, w, label="Kích thước tệp", color="#A5A5A5")
        ax_.bar(x + w/2, a_, w, label="Vùng nhớ tensor", color="#4472C4")
        for i in range(len(V)):
            ax_.text(x[i] - w/2, f_[i] + 2.5, f"{f_[i]:.0f} %",
                     ha="center", fontsize=8)
            ax_.text(x[i] + w/2, a_[i] + 2.5, f"{a_[i]:.0f} %",
                     ha="center", fontsize=8)
        ax_.set_xticks(x); ax_.set_xticklabels(LBL); ax_.set_ylim(0, 120)
        ax_.set_title(f"{tag} — mốc FP32: {b_.size_kb:.0f} KB tệp, "
                      f"{b_.arena_kb:.0f} KB arena", fontsize=10)
        ax_.set_ylabel("% so với FP32")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Lượng tử hóa: lợi ích nằm ở vùng nhớ tensor, "
                 "không phải ở kích thước tệp")
    fig.tight_layout(); fig.savefig(F / "h6_luongtuhoa.png", dpi=160)
    plt.close(fig); print("  h6_luongtuhoa.png")

# ============ HINH 7: kiem chung H2 ============
if cur_d is not None or cur_n is not None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for tag, cur, name in [("dscnn_nho", cur_d, "Tầng lọc DS-CNN nhỏ"),
                           ("nguong", cur_n, "Tầng lọc ngưỡng")]:
        if cur is None:
            continue
        g = (cur.groupby("op").mean(numeric_only=True).reset_index()
                .sort_values("activation_rate"))
        ax.plot(g.activation_rate * 100, g.sys_sens, "-", lw=2,
                color=C[tag], label=f"{name} — toàn hệ thống")
        ax.plot(g.activation_rate * 100, g.tier1_sens, "--", lw=1.3,
                color=C[tag], alpha=0.65, label=f"{name} — riêng tầng lọc")
    ax.set_xlabel("Tỉ lệ kích hoạt tầng phân loại (%)")
    ax.set_ylabel("Độ nhạy mức cửa sổ")
    ax.set_title("Giả thuyết H2: độ nhạy hệ thống không bao giờ vượt\n"
                 "độ nhạy của riêng tầng lọc (nét liền luôn dưới nét đứt)")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(F / "h7_kiemchung_h2.png", dpi=160)
    plt.close(fig); print("  h7_kiemchung_h2.png")

# ============ HINH 8: diem lam viec phan tang ============
if cas_d is not None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for tag, cas, name in [("dscnn_nho", cas_d, "DS-CNN nhỏ"),
                           ("nguong", cas_n, "Ngưỡng")]:
        if cas is None:
            continue
        g = cas.groupby("target_sens_val").mean(numeric_only=True).reset_index()
        axes[0].plot(g.activation_rate * 100, g.event_recall, "o-",
                     ms=7, lw=2, color=C[tag], label=name)
        for _, r_ in g[g.target_sens_val <= 0.99].iterrows():
            axes[0].annotate(f"{r_.target_sens_val:g}",
                             (r_.activation_rate * 100, r_.event_recall),
                             fontsize=7, xytext=(4, -10),
                             textcoords="offset points")
        axes[1].plot(g.activation_rate * 100, g.fa_per_hour, "s--",
                     ms=7, lw=2, color=C[tag], label=name)
    axes[0].set_xlabel("Tỉ lệ kích hoạt tầng phân loại (%)")
    axes[0].set_ylabel("Độ nhạy mức sự kiện")
    axes[0].set_title("Đánh đổi giữa chi phí và độ nhạy\n"
                      "Nhãn là mục tiêu độ nhạy tầng lọc trên tập kiểm định")
    axes[0].legend()
    axes[1].set_xlabel("Tỉ lệ kích hoạt tầng phân loại (%)")
    axes[1].set_ylabel("Cảnh báo sai mỗi giờ ghi hình")
    axes[1].set_title("Cảnh báo sai theo tỉ lệ kích hoạt")
    axes[1].legend()
    fig.tight_layout(); fig.savefig(F / "h8_diem_lam_viec.png", dpi=160)
    plt.close(fig); print("  h8_diem_lam_viec.png")

# ============ HINH 9: duong cong Precision-Recall ============
try:
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ok = False
    for tag in ["b1", "b2"]:
        files = sorted(glob.glob(str(R / "preds" / f"{tag}_*.npy")))
        if not files:
            continue
        ys, ps = [], []
        for f in files:
            a = np.load(f)
            ys.append(a[0]); ps.append(a[1])
        yy = np.concatenate(ys); pp = np.concatenate(ps)
        p_, r_, _ = precision_recall_curve(yy, pp)
        ap = average_precision_score(yy, pp)
        ax.plot(r_, p_, lw=2, color=C[tag.upper()],
                label=f"{tag.upper()} — AP = {ap:.4f}")
        ok = True
    if ok:
        _pr = float(yy.mean())   # ti le duong thuc te cua tap LOSO-SA gop
        ax.axhline(_pr, color="gray", ls=":", lw=1.2,
                   label=f"Mốc ngẫu nhiên ({_pr*100:.2f} %)".replace(".", ","))
        ax.set_xlabel("Độ nhạy (Recall)")
        ax.set_ylabel("Độ chính xác (Precision)")
        ax.set_ylim(0, 1.02)
        ax.set_title("Đường cong Precision–Recall, gộp 23 vòng LOSO nhóm SA\n"
                     f"Mức cửa sổ, tỉ lệ lớp dương {_pr*100:.2f} %".replace(".", ","))
        ax.legend(loc="lower left")
        fig.tight_layout(); fig.savefig(F / "h9_precision_recall.png", dpi=160)
        print("  h9_precision_recall.png")
    else:
        print("  [bo qua] h9 chua co du lieu trong results/preds/")
    plt.close(fig)
except ImportError:
    print("  [bo qua] h9 can scikit-learn")

# ============ HINH 10: uoc luong so voi do that ============
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
names = ["Tầng lọc\nDS-CNN nhỏ", "B2", "B1"]
keys = ["tang_loc", "B2", "B1"]
est = [ARENA_EST_KB[k] for k in keys]
mea = [ARENA_KB[k] for k in keys]
x = np.arange(3); w = 0.36
axes[0].bar(x - w/2, est, w, label="Ước lượng trên máy tính", color="#A5A5A5")
axes[0].bar(x + w/2, mea, w, label="Đo trên ESP32-S3", color="#4472C4")
for i in range(3):
    axes[0].text(x[i], max(est[i], mea[i]) + 2.5, f"×{est[i]/mea[i]:.2f}",
                 ha="center", fontsize=9.5, weight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(names)
axes[0].set_ylabel("Vùng nhớ tensor (KB)")
axes[0].set_ylim(0, max(est) * 1.2)
axes[0].set_title("Ước lượng bi quan gần 3 lần")
axes[0].legend(fontsize=8)

rel_mac = [MAC[k] / MAC["tang_loc"] for k in keys]
rel_lat = [LATENCY_US[k] / LATENCY_US["tang_loc"] for k in keys]
axes[1].bar(x - w/2, rel_mac, w, label="Theo số phép nhân cộng", color="#A5A5A5")
axes[1].bar(x + w/2, rel_lat, w, label="Theo độ trễ đo thật", color="#C00000")
axes[1].set_yscale("log")
for i in range(3):
    axes[1].text(x[i] - w/2, rel_mac[i] * 1.18, f"{rel_mac[i]:.1f}×",
                 ha="center", fontsize=8)
    axes[1].text(x[i] + w/2, rel_lat[i] * 1.18, f"{rel_lat[i]:.1f}×",
                 ha="center", fontsize=8)
axes[1].set_xticks(x); axes[1].set_xticklabels(names)
axes[1].set_ylabel("Chi phí tương đối so với tầng lọc (thang log)")
axes[1].set_ylim(0.5, 300)
_sai = (MAC["B1"] / MAC["tang_loc"]) / (LATENCY_US["B1"] / LATENCY_US["tang_loc"])
axes[1].set_title(f"Số phép tính phóng đại chênh lệch {_sai:.1f} lần\ngiữa hai họ kiến trúc".replace(".", ","))
axes[1].legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(F / "h10_uocluong_vs_dothat.png", dpi=160)
plt.close(fig); print("  h10_uocluong_vs_dothat.png")

# ============ HINH 11: bien danh doi ============
if b1 is not None and b2 is not None and cas_d is not None:
    g = cas_d.groupby("target_sens_val").mean(numeric_only=True).reset_index()
    sel = g[np.isclose(g.target_sens_val, 0.98)]
    if len(sel):
        best = sel.iloc[0]
        lat_cas = LATENCY_US["tang_loc"] + LATENCY_US["B1"] * best.activation_rate
        pts = [
            ("B1 đối chứng\n(chất lượng FP32, độ trễ INT8)", LATENCY_US["B1"], b1.event_recall.mean(), "#4472C4"),
        ] + ([("B1 INT8 cùng lượt\nvới phân tầng", LATENCY_US["B1"],
               b1_cung_luot.event_recall.mean(), "#2F4B7C")]
             if b1_cung_luot is not None else []) + [
            ("B2 chạy độc lập", LATENCY_US["B2"], b2.event_recall.mean(), "#ED7D31"),
            ("Kiến trúc phân tầng", lat_cas, best.event_recall, "#70AD47"),
        ]
        # Them B1, B2 o 10 Hz: chat luong LOSO dau phay dong (run_tanso.py),
        # do tre INT8 do tren thiet bi (results/esp32_measurements/tanso_bench.txt)
        try:
            import io as _io
            _ts = pd.read_csv("results/tanso_tonghop.csv")
            _L = [l for l in open("results/esp32_measurements/tanso_bench.txt", encoding="utf-8")
                  if l.startswith("TANSO,")]
            _tb = pd.read_csv(_io.StringIO("".join(_L)),
                              names="x,lap,ten,fs,win,mac,tep,arena,tb,mn,mx,golden".split(","))
            _lat = _tb.groupby("ten").tb.mean()
            for _m, _col in [("B1", "#4472C4"), ("B2", "#ED7D31")]:
                _r = _ts[(_ts.model == _m) & (_ts.fs == 10)].iloc[0]
                pts.append((f"{_m} ở 10 Hz\n(chất lượng FP32, độ trễ INT8)",
                            _lat[f"{_m.lower()}_10hz"], _r.event_recall_mean, _col + "|rong"))
        except Exception as _e:
            print("  h11: bo qua diem 10 Hz:", _e)
        fig, ax = plt.subplots(figsize=(9.5, 6))
        OFF = {"B2 ở 10 Hz": (-20, -52), "B1 ở 10 Hz": (14, -8), "B2 chạy": (10, 12),
               "Kiến trúc": (-30, -44), "B1 INT8": (-150, 10), "B1 đối chứng": (-170, -40)}
        for name, lat, rec, col in pts:
            rong = col.endswith("|rong"); col = col.split("|")[0]
            if rong:
                ax.scatter(lat / 1000, rec, s=200, facecolors="white", edgecolors=col,
                           linewidths=2.2, zorder=3)
            else:
                ax.scatter(lat / 1000, rec, s=220, color=col, zorder=3,
                           edgecolors="white", linewidths=1.5)
            dx, dy = next((v for k, v in OFF.items() if name.startswith(k)), (12, -24))
            ax.annotate(f"{name}\n{lat/1000:.2f} ms | {rec:.4f}".replace(".", ","),
                        (lat / 1000, rec), fontsize=8.5,
                        xytext=(dx, dy), textcoords="offset points")
        ax.set_xlabel("Độ trễ đo trên ESP32-S3 (ms)")
        ax.set_ylabel("Độ nhạy mức sự kiện")
        ax.set_xlim(0, 10); ax.set_ylim(0.975, 0.998)
        ax.set_title("Biên đánh đổi: độ nhạy mức sự kiện theo độ trễ đo thật\n"
                     "Phương án ở góc trên bên trái là tốt nhất")
        fig.tight_layout(); fig.savefig(F / "h11_bien_danhdoi.png", dpi=160)
        plt.close(fig); print("  h11_bien_danhdoi.png")

print("\nXong. Cac hinh nam trong thu muc figures/")