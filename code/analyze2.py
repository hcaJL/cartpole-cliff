import numpy as np, torch, torch.nn as nn, json
torch.set_num_threads(2)
THR=12*2*np.pi/360
d=np.load("data2.npz"); thg,omg,Qg,Tg=d["thg"],d["omg"],d["Qg"],d["Tg"]
G=thg.shape[0]; th1=thg[0]; om1=omg[:,0]
Q=Qg.reshape(G,G,2); V=Q.max(2); Tv=Tg.max(1).reshape(G,G)
saved=Tv>=100
def make(h): return nn.Sequential(nn.Linear(4,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2))
def pred(ck,sd,h,th,om):
    n=make(h); n.load_state_dict(sd); z=np.zeros(len(th))
    x=torch.tensor(np.stack([z,z,th,om],1)*ck["scale"],dtype=torch.float32)
    with torch.no_grad(): return n(x).numpy()
out={}
out["T_doomed_max"]=int(Tv[~saved].max()); out["T_saved_min"]=int(Tv[saved].min())
out["V_doomed_max"]=float(V[~saved].max()); out["V_saved_min"]=float(V[saved].min())
out["frac_saved"]=float(saved.mean())
sw=[int(np.sum(saved[1:,j]!=saved[:-1,j])) for j in range(G)]
out["switch_counts"]=dict(zip(*[a.tolist() for a in np.unique(sw,return_counts=True)]))
lo=np.full(G,np.nan); hi=np.full(G,np.nan)
for j in range(G):
    idx=np.where(saved[:,j])[0]
    if len(idx): lo[j]=om1[idx.min()]; hi[j]=om1[idx.max()]
dist=np.minimum(abs(omg-lo[None,:]),abs(omg-hi[None,:])); dist[np.isnan(dist)]=9
for t in [-0.209,-0.15,0.0,0.15,0.19,0.209]:
    j=np.argmin(abs(th1-t)); out[f"saved_omega_interval@{t}"]=[round(float(lo[j]),3),round(float(hi[j]),3)]
crit=np.abs(Q[:,:,0]-Q[:,:,1])>50
out["frac_critical"]=float(crit.mean()); out["critical_within0p1_of_cliff"]=float((crit&(dist<0.1)).sum()/crit.sum())
out["critical_median_dist"]=float(np.median(dist[crit]))
best_left=(Q[:,:,0]>Q[:,:,1]+1e-9); out["frac_left_strictly_better"]=float(best_left.mean())
near=dist<0.1
res={}
for tag,h in [("16",16),("64",64),("256",256),("64norm",64)]:
    ck=torch.load(f"net{tag}.pt",weights_only=False)
    for st,sd in [("final",ck["final"])]+[(f"step{k}",v) for k,v in ck["snaps"].items() if k!=30000]:
        q=pred(ck,sd,h,thg.ravel(),omg.ravel()).reshape(G,G,2); vn=q.max(2)
        err=np.abs(vn-V); big=err>20
        ch=q.argmax(2); qs=np.take_along_axis(Q,ch[...,None],2)[...,0]; regret=V-qs
        r=dict(frac_err20=float(big.mean()), share_err20_within0p1=float((big&near).sum()/max(big.sum(),1)),
               mae_near=float(err[near].mean()), mae_far=float(err[~near].mean()),
               frac_regret10=float((regret>10).mean()), regret10_among_critical=float((regret[crit]>10).mean()),
               share_regret10_within0p1=float(((regret>10)&near).sum()/max((regret>10).sum(),1)))
        for t in [0.15,0.209]:
            om=np.linspace(-2.5,2.5,5001); th=np.full_like(om,t)
            vv=pred(ck,sd,h,th,om).max(1); j=np.argmin(abs(th1-t)); jc=hi[j]
            a=np.median(vv[(om<jc-0.3)&(om>jc-0.8)]); b=np.median(vv[(om>jc+0.3)&(om<jc+0.8)])
            J=a-b; mid=(vv<a-0.1*J)&(vv>b+0.1*J)&(abs(om-jc)<0.5)
            r[f"width10_90@{t}"]=round(float(om[mid].max()-om[mid].min()),3) if mid.any() else 0.0
        res[f"h{tag}_{st}"]=r
out["nets"]=res
json.dump(out,open("metrics2.json","w"),indent=1)
print(json.dumps(out,indent=1))
