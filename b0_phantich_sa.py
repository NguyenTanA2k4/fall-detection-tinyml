import numpy as np, pandas as pd, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
d=np.load(sys.argv[1],allow_pickle=True)
X,y,subject,activity=d["X"],d["y"],d["subject"].astype(str),d["activity"].astype(str)
THR=3.12
sa=np.char.startswith(subject,"SA"); peak=np.sqrt((X**2).sum(2)).max(1); pos=(y==1)
print("== Bang ADL (SA, nguong 3,12 g) ==")
for c in ["D04","D03","D19","D06","D18","D11","D13","D07","D05"]:
    m=sa&(y==0)&(activity==c); k=(peak[m]>THR).sum(); print(c,k,m.sum(),round(k/m.sum()*100,1))
G={"F01":"di bo","F02":"di bo","F03":"di bo","F04":"di bo","F05":"chay bo","F06":"di bo","F07":"di bo","F08":"dung day","F09":"dung day","F10":"ngoi xuong","F11":"ngoi xuong","F12":"ngoi xuong","F13":"ngoi","F14":"ngoi","F15":"ngoi"}
print("== Bo sot theo tu the (SA, gop cua so) ==")
for g in ["chay bo","di bo","dung day","ngoi xuong","ngoi"]:
    codes=[c for c,v in G.items() if v==g]; m=sa&pos&np.isin(activity,codes)
    print(g, round((peak[m]<=THR).mean()*100,1), m.sum())
print("F05 nen > nguong", round((peak[sa&(y==0)&(activity=="F05")]>THR).mean()*100,1))
print("F05 dinh bo sot", round((peak[sa&pos&(activity=="F05")]<=THR).mean()*100,1))
print("median D04 SA", np.median(peak[sa&(activity=="D04")]), "median F13 pos SA", np.median(peak[sa&pos&(activity=="F13")]))
meds={a:np.median(peak[sa&pos&(activity==a)]) for a in G}
print("hardest fall code", min(meds,key=meds.get), min(meds.values()))
# figure
name={"di bo":"đang đi bộ","chay bo":"đang chạy bộ","dung day":"đang đứng dậy","ngoi xuong":"đang ngồi xuống","ngoi":"đang ngồi"}
col={"ngoi":"#C00000","ngoi xuong":"#ED7D31","dung day":"#FFC000","di bo":"#4472C4","chay bo":"#70AD47"}
order=sorted(G,key=lambda a:meds[a])
plt.rcParams.update({"font.family":"DejaVu Sans"})
dec=FuncFormatter(lambda v,p:f"{v:g}".replace(".",","))
fig,ax=plt.subplots(1,2,figsize=(13,5))
bp=ax[0].boxplot([peak[sa&pos&(activity==a)] for a in order],tick_labels=order,patch_artist=True,showfliers=False)
for b,a in zip(bp["boxes"],order): b.set_facecolor(col[G[a]]); b.set_alpha(.7)
ax[0].axhline(THR,color="k",ls="--",lw=1.2,label="Ngưỡng B0 = 3,12 g")
from matplotlib.patches import Patch
h=[Patch(color=col[k],alpha=.7,label=name[k]) for k in ["chay bo","di bo","dung day","ngoi xuong","ngoi"]]
ax[0].legend(handles=h+[ax[0].get_lines()[-1]],fontsize=8)
ax[0].set_ylabel("Đỉnh SMV của cửa sổ dương (g)"); ax[0].set_title("Đỉnh gia tốc theo kiểu ngã (nhóm SA)")
ax[0].tick_params(axis="x",rotation=90); ax[0].grid(axis="y",alpha=.3); ax[0].yaxis.set_major_formatter(dec)
subs=sorted(np.unique(subject[sa])); med=[np.median(peak[pos&(subject==s)]) for s in subs]
ax[1].bar(range(len(subs)),med,color=["#C00000" if s=="SA23" else "#4472C4" for s in subs])
ax[1].axhline(THR,color="k",ls="--",lw=1.2,label="Ngưỡng B0 = 3,12 g")
ax[1].set_xticks(range(len(subs))); ax[1].set_xticklabels(subs,rotation=90,fontsize=7)
ax[1].set_ylabel("Đỉnh SMV trung vị (g)"); ax[1].set_title("Đỉnh gia tốc trung vị theo đối tượng"); ax[1].legend(); ax[1].grid(axis="y",alpha=.3); ax[1].yaxis.set_major_formatter(dec)
fig.tight_layout(); fig.savefig(sys.argv[2],dpi=160)
