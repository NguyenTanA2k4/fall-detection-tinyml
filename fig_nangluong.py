"""Hinh nang luong (fig:nangluong) tu results/esp32_measurements/power_bench.txt."""
import io
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"

SRC = "results/esp32_measurements/power_bench.txt"
OUT = "khoaluan/fig/nangluong.png"
R_KICH_HOAT = 0.0481          # ti le kich hoat tang 2 o tab:h1
V5 = None                      # dien ap 5 V lay tu che do nen

txt = open(SRC, encoding="utf-8").read()
csv = txt.split("--- DU LIEU THO")[1].split("\n", 1)[1].split("\n\n")[0]
d = pd.read_csv(io.StringIO(csv))
g = d.groupby("ten", sort=False).agg(P=("P_mW", "mean"), V=("mean_V", "mean"),
                                     n=("n_suyluan", "mean"), dur=("dur_ms", "mean"))
P0 = g.P["nen_khong_suy_luan"]; V5 = g.V["nen_khong_suy_luan"]
E = (g.P - P0) * g.dur / 1000 / g.n * 1000          # uJ moi lan suy luan
E_pt = E["lien_tuc_tang_loc"] + R_KICH_HOAT * E["lien_tuc_B1"]

names = ["B1 50 Hz", "B2 50 Hz", "Phân tầng 50 Hz", "Tầng lọc 50 Hz", "B1 10 Hz", "B2 10 Hz"]
vals = [E["lien_tuc_B1"], E["lien_tuc_B2"], E_pt, E["lien_tuc_tang_loc"],
        E["lien_tuc_B1_10Hz"], E["lien_tuc_B2_10Hz"]]
cols = ["#7f7f7f", "#7f7f7f", "#ED7D31", "#F4B183", "#4472C4", "#4472C4"]

fig, ax = plt.subplots(1, 2, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
b = ax[0].bar(range(len(names)), vals, color=cols, edgecolor="black", linewidth=0.6)
for i, v in enumerate(vals):
    ax[0].text(i, v + 15, f"{v:,.1f}".replace(",", "X").replace(".", ",").replace("X", "."),
               ha="center", va="bottom", fontsize=10, fontweight="bold")
ax[0].set_xticks(range(len(names)))
ax[0].set_xticklabels([n.replace(" ", "\n", 1) if n.startswith("Phân") or n.startswith("Tầng") else n.replace(" 50", "\n50").replace(" 10", "\n10") for n in names], fontsize=9.5)
ax[0].set_ylabel("Năng lượng mỗi cửa sổ (µJ)")
ax[0].set_title("(a) Năng lượng suy luận mỗi cửa sổ, đo ở phía 5 V")
ax[0].set_ylim(0, max(vals) * 1.15)
ax[0].grid(axis="y", alpha=0.35)
ax[0].text(2, E_pt * 1.55, f"r = {R_KICH_HOAT*100:.2f} %".replace(".", ","), ha="center", fontsize=9, style="italic")

# (b) cong suat o nhip 1 cua so moi giay, thang log
items = [("B2 10 Hz (suy luận)", E["lien_tuc_B2_10Hz"] / 1000, "#4472C4"),
         ("Phân tầng 50 Hz (suy luận)", E_pt / 1000, "#ED7D31"),
         ("B2 50 Hz (suy luận)", E["lien_tuc_B2"] / 1000, "#7f7f7f"),
         ("B1 10 Hz (suy luận)", E["lien_tuc_B1_10Hz"] / 1000, "#4472C4"),
         ("B1 50 Hz (suy luận)", E["lien_tuc_B1"] / 1000, "#7f7f7f"),
         ("MPU6050 chỉ gia tốc kế (datasheet)", 0.5 * V5, "#A9D18E"),
         ("MPU6050 đủ các khối (datasheet)", 3.9 * V5, "#A9D18E"),
         ("Bo ESP32-S3 ở chế độ nền (đo)", P0, "#404040")]
y = np.arange(len(items))
ax[1].barh(y, [v for _, v, _ in items], color=[c for *_, c in items], edgecolor="black", linewidth=0.6)
ax[1].set_xscale("log")
for i, (_, v, _) in enumerate(items):
    s = f"{v:.2f}" if v < 10 else f"{v:.1f}"
    ax[1].text(v * 1.12, i, s.replace(".", ",") + " mW", va="center", fontsize=9.5)
ax[1].set_yticks(y); ax[1].set_yticklabels([n for n, *_ in items], fontsize=9.5)
ax[1].set_xlim(0.08, 2000)
ax[1].set_xlabel("Công suất ở phía 5 V (mW), thang log")
ax[1].set_title("(b) Ở nhịp một cửa sổ mỗi giây")
ax[1].grid(axis="x", alpha=0.35, which="both")
plt.tight_layout()
plt.savefig(OUT, dpi=200)
print("da luu", OUT, "| E:", {k: round(v, 1) for k, v in zip(names, vals)})
