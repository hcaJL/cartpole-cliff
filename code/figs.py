import numpy as np, torch, torch.nn as nn, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
torch.set_num_threads(2)
for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family":"Noto Sans CJK TC","font.size":13,"axes.edgecolor":"#4A5568","axes.labelcolor":"#1F2A37",
  "xtick.color":"#4A5568","ytick.color":"#4A5568","axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#FFFDF9","axes.facecolor":"#FFFDF9"})
NAVY="#1F2A37"; ORANGE="#B5651D"; LORANGE="#E8A55A"; BLUE="#2F6FB0"; GRAY="#4A5568"; CREAM="#F7F5F0"
THR=12*2*np.pi/360; TAU=0.02
d=np.load("data2.npz"); thg,omg,Qg,Tg=d["thg"],d["omg"],d["Qg"],d["Tg"]
G=thg.shape[0]; th1=thg[0]; om1=omg[:,0]
Q=Qg.reshape(G,G,2); V=Q.max(2); Tv=Tg.max(1).reshape(G,G); saved=Tv>=100
crop=np.abs(omg)<=2.0
def make(h): return nn.Sequential(nn.Linear(4,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2))
def pred(ck,sd,h,th,om):
    n=make(h); n.load_state_dict(sd); z=np.zeros(len(th))
    x=torch.tensor(np.stack([z,z,th,om],1)*ck["scale"],dtype=torch.float32)
    with torch.no_grad(): return n(x).numpy()
CK={t:torch.load(f"net{t}.pt",weights_only=False) for t in ["16","64","256","64norm"]}
H={"16":16,"64":64,"256":256,"64norm":64}
lo=np.full(G,np.nan); hi=np.full(G,np.nan)
for j in range(G):
    idx=np.where(saved[:,j])[0]; lo[j]=om1[idx.min()]; hi[j]=om1[idx.max()]
dist=np.minimum(abs(omg-lo[None,:]),abs(omg-hi[None,:]))
near=(dist<0.1)&crop; far=(~(dist<0.1))&crop
crit=(np.abs(Q[:,:,0]-Q[:,:,1])>50)&crop
M={"crop":"|omega|<=2, x=xdot=0, theta in [-thr,thr]",
   "T_doomed_max_crop":int(Tv[crop&~saved].max()),"T_saved_min_crop":int(Tv[crop&saved].min()),
   "frac_saved_T200_among_saved":float((Tv[crop&saved]==200).mean()),
   "V_doomed_max":float(V[crop&~saved].max()),"V_saved_min":float(V[crop&saved].min()),
   "frac_critical":float(crit.sum()/crop.sum()),"frac_near":float(near.sum()/crop.sum())}
nets={}
for t in ["16","64","256","64norm"]:
    for st,sd in [("final",CK[t]["final"]),("step1000",CK[t]["snaps"][1000]),("step5000",CK[t]["snaps"][5000])]:
        q=pred(CK[t],sd,H[t],thg.ravel(),omg.ravel()).reshape(G,G,2); vn=q.max(2); err=np.abs(vn-V)
        big=(err>20)&crop; ch=q.argmax(2); regret=V-np.take_along_axis(Q,ch[...,None],2)[...,0]
        r=dict(mae_near=float(err[near].mean()),mae_far=float(err[far].mean()),frac_err20=float(big.sum()/crop.sum()),
               share_err20_near=float((big&near).sum()/big.sum()),
               regret10_crit=float((regret[crit]>10).mean()), regret10_all=float(((regret>10)&crop).sum()/crop.sum()))
        om=np.linspace(0.0,2.0,4001); th=np.full_like(om,0.15)
        vv=pred(CK[t],sd,H[t],th,om).max(1); jc=hi[np.argmin(abs(th1-0.15))]
        a=np.median(vv[(om<jc-0.3)&(om>jc-0.8)]); b=np.median(vv[(om>jc+0.3)&(om<jc+0.8)]); J=a-b
        mid=(vv<a-0.1*J)&(vv>b+0.1*J)&(abs(om-jc)<0.6); r["width10_90_theta0.15"]=round(float(om[mid].max()-om[mid].min()),2)
        r["V_at_saved_side_0.15"]=float(np.interp(jc-0.01,om,vv)); r["V_at_doomed_side_0.15"]=float(np.interp(jc+0.01,om,vv))
        nets[f"h{t}_{st}"]=r
M["nets"]=nets
json.dump(M,open("metrics_final.json","w"),indent=1); print(json.dumps(M,indent=1))

ext=[-THR,THR,-2.0,2.0]
# Fig 1: cliff map
fig,ax=plt.subplots(figsize=(7.2,5.0),dpi=200)
m=saved[crop[:,0]]  # rows with |om|<=2
cmap=ListedColormap([LORANGE,"#DDE6F0"])
ax.imshow(saved[np.abs(om1)<=2.0].astype(int),origin="lower",extent=ext,aspect="auto",cmap=cmap,interpolation="nearest")
for s in [-1,1]: ax.axvline(s*THR,color=NAVY,lw=1.5,ls="--")
tt=np.linspace(-THR,THR,50)
ax.plot(tt,(THR-tt)/TAU,color=ORANGE,lw=1.6,ls=":",label="|θ + 0.02ω| = 0.2094（線的外側：下一步一定結束）"); ax.plot(tt,(-THR-tt)/TAU,color=ORANGE,lw=1.2,ls=":")
ax.set_xlim(-THR-0.004,THR+0.004); ax.set_ylim(-2,2)
pts=[(0.190,1.128,"第 3 列的 s",ORANGE)]
for x,y,lab,c in pts:
    ax.plot(x,y,"o",ms=7,mfc="white",mec=NAVY,mew=1.8,zorder=5); ax.annotate(lab,(x,y),xytext=(-92,4),textcoords="offset points",fontsize=12,color=NAVY,weight="bold")
ax.text(-0.06,0.1,"救得回來\n（撐過 100 步以上）",color=NAVY,fontsize=13,ha="center")
ax.text(0.155,1.55,"救不回來\n（8 步內倒下）",color=NAVY,fontsize=13,ha="center")
ax.text(THR-0.002,-1.85,"θ = 0.2094\nepisode 結束",color=NAVY,fontsize=10,ha="right")
ax.legend(loc="lower left",frameon=False,fontsize=10,bbox_to_anchor=(0.0,-0.02))
ax.set_xlabel("桿子角度 θ（rad）"); ax.set_ylabel("角速度 ω（rad/s）")
fig.tight_layout(); fig.savefig("fig_cliff.png",facecolor=fig.get_facecolor()); plt.close(fig)

# Fig 2: 1D cut, widths
om=np.linspace(0.2,2.0,3001); th=np.full_like(om,0.15)
import subprocess
inp="\n".join(f"0 0 0.15 {w:.9f}" for w in om)+"\n"
T=np.array([[int(v) for v in l.split()] for l in subprocess.run(["./surv","200","10"],input=inp,capture_output=True,text=True).stdout.strip().split("\n")])
Vt=((1-0.99**T)/0.01).max(1)
def cut(fig_name,series,title):
    fig,ax=plt.subplots(figsize=(7.2,4.2),dpi=200)
    ax.plot(om,Vt,color=NAVY,lw=3.0,label="真正的價值 V*",zorder=5)
    for lab,(t,sd),c,ls in series:
        ax.plot(om,pred(CK[t],sd,H[t],th,om).max(1),color=c,lw=2.0,ls=ls,label=lab)
    ax.set_xlabel("角速度 ω（rad/s），角度固定 θ = 0.15"); ax.set_ylabel("價值（γ = 0.99）")
    ax.set_ylim(-5,95); ax.legend(frameon=False,fontsize=11,loc="upper right")
    fig.tight_layout(); fig.savefig(fig_name,facecolor=fig.get_facecolor()); plt.close(fig)
cut("fig_width.png",[("每層 16 個神經元",("16",CK["16"]["final"]),LORANGE,"-"),("每層 64 個神經元（Unit 6 的 QNetwork）",("64",CK["64"]["final"]),ORANGE,"-"),("每層 256 個神經元",("256",CK["256"]["final"]),BLUE,"-")],"")
cut("fig_steps.png",[("訓練 1,000 步",("64",CK["64"]["snaps"][1000]),LORANGE,"-"),("訓練 5,000 步",("64",CK["64"]["snaps"][5000]),ORANGE,"-"),("訓練 30,000 步",("64",CK["64"]["final"]),BLUE,"-")],"")

# Fig 3: error map h64
q=pred(CK["64"],CK["64"]["final"],64,thg.ravel(),omg.ravel()).reshape(G,G,2); err=np.abs(q.max(2)-V)
fig,ax=plt.subplots(figsize=(7.2,5.0),dpi=200)
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list("e",["#FFFDF9",LORANGE,ORANGE,NAVY])
im=ax.imshow(err[np.abs(om1)<=2.0],origin="lower",extent=ext,aspect="auto",cmap=cm,vmin=0,vmax=60,interpolation="nearest")
ax.contour(thg[np.abs(om1)<=2.0],omg[np.abs(om1)<=2.0],saved[np.abs(om1)<=2.0].astype(float),levels=[0.5],colors=[BLUE],linewidths=1.0,linestyles="--")
cb=fig.colorbar(im,ax=ax); cb.set_label("|網路估的價值 − 真正的價值|"); cb.outline.set_visible(False)
ax.set_xlabel("桿子角度 θ（rad）"); ax.set_ylabel("角速度 ω（rad/s）")
fig.tight_layout(); fig.savefig("fig_err.png",facecolor=fig.get_facecolor()); plt.close(fig)
