"""
Phan tich log cong noi tiep cua firmware fall_demo.

Cach dung:
    python phan_tich_demo.py results\\logs\\demo_kichban1.txt

Doi chieu moc (nut BOOT, bam ngay khi thuc hien cu nga mo phong) voi canh bao:
    - Canh bao trong [moc - TRUOC_S, moc + SAU_S]  -> phat hien dung
    - Moc khong co canh bao nao trong khoang do   -> bo sot
    - Canh bao khong gan moc nao                  -> canh bao sai
Khoang SAU_S = 3 s vi canh bao den cham nhat ~2,2 s sau va cham
(buoc nhay 1 s + tre bo loc 0,2 s + cua so phai chua dinh o gan giua).
Che do B1 o 10 Hz (log co dong "CHE DO: B1 o 10 Hz"): bo loc tre 1 s nen
canh bao den cham nhat ~3,0 s -> tu dong dung SAU_S = 4 s.
"""
import re
import sys
from pathlib import Path

TRUOC_S, SAU_S = 1.0, 3.0

path = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_log.txt")
text = path.read_text(encoding="utf-8", errors="replace")
che_do_10hz = "CHE DO: B1 o 10 Hz" in text
if che_do_10hz:
    SAU_S = 4.0
print(f"Che do: {'B1 o 10 Hz' if che_do_10hz else 'phan tang 50 Hz'} | "
      f"cua so ghep moc: [-{TRUOC_S:.0f} s, +{SAU_S:.0f} s]\n")

re_win = re.compile(r"^\[\s*([\d.]+) s\] dinh\s+([\d.]+) g \| tang1\s+(\S+)\s*\| tang2\s+(\S+)\s*"
                    r"\|\s*([\d.]+) ms(.*)$")
re_mark = re.compile(r"### MOC #(\d+) \(nut BOOT\) luc ([\d.]+) s ###")

wins, marks, alarms = [], [], []
for line in text.splitlines():
    m = re_win.match(line.strip())
    if m:
        t, peak, p1, p2, ms, tail = m.groups()
        act = p2 != "-"
        wins.append((float(t), float(peak), float(p1) if p1 != "-" else -1.0, act, float(ms)))
        if "CANH BAO NGA" in tail:
            alarms.append(float(t))
        continue
    m = re_mark.search(line)
    if m:
        marks.append(float(m.group(2)))

if not wins:
    sys.exit("Khong tim thay dong cua so nao trong log.")

dur_h = (wins[-1][0] - wins[0][0] + 1) / 3600
n_act = sum(w[3] for w in wins)
ms_only = [w[4] for w in wins if not w[3]]
ms_act = [w[4] for w in wins if w[3]]

used = set()
tp, missed = 0, []
for k, mt in enumerate(marks, 1):
    hit = [a for a in alarms if mt - TRUOC_S <= a <= mt + SAU_S and a not in used]
    if hit:
        tp += 1
        used.add(hit[0])
        print(f"  Moc #{k:2d} luc {mt:7.1f} s -> canh bao luc {hit[0]:7.1f} s "
              f"(sau {hit[0]-mt:+.1f} s)")
    else:
        missed.append(k)
        print(f"  Moc #{k:2d} luc {mt:7.1f} s -> BO SOT")
fa = [a for a in alarms if a not in used]

print("\n" + "=" * 60)
print(f"Thoi luong              : {dur_h*60:.1f} phut ({len(wins)} cua so)")
print(f"Ti le kich hoat tang 2  : {n_act}/{len(wins)} = {100*n_act/len(wins):.2f} %")
if ms_only:
    print(f"Xu ly chi tang loc      : {min(ms_only):.2f}-{max(ms_only):.2f} ms")
if ms_act:
    tb = sum(ms_act) / len(ms_act)
    print(f"Xu ly co B1             : {min(ms_act):.2f}-{max(ms_act):.2f} ms (TB {tb:.2f} ms)")
print(f"Cu nga mo phong (moc)   : {len(marks)}")
if marks:
    print(f"Phat hien dung          : {tp}/{len(marks)} = {tp/len(marks):.3f}")
    print(f"Bo sot                  : {missed if missed else 'khong'}")
print(f"Canh bao sai            : {len(fa)} ({len(fa)/dur_h:.1f} moi gio)")
if fa:
    print(f"  luc: {', '.join(f'{a:.1f}' for a in fa)} s")
print("=" * 60)
