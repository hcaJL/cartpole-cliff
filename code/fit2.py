import numpy as np, subprocess, torch, torch.nn as nn, json, time, sys
torch.set_num_threads(2)
THR=12*2*np.pi/360; GAM=0.99; H=200
def surv(th,om):
    inp="\n".join(f"0 0 {t:.9f} {w:.9f}" for t,w in zip(th,om))+"\n"
    out=subprocess.run(["./surv",str(H),"10"],input=inp,capture_output=True,text=True).stdout
    return np.array([[int(v) for v in l.split()] for l in out.strip().split("\n")])
def disc(T): return (1-GAM**T)/(1-GAM)
OMLO,OMHI=-2.5,2.5
rng=np.random.default_rng(0)
# training set: uniform on the slice
Ntr=20000
tht=rng.uniform(-THR,THR,Ntr); omt=rng.uniform(OMLO,OMHI,Ntr)
Qtr=disc(surv(tht,omt))
# test grid
G=401
thg,omg=np.meshgrid(np.linspace(-THR,THR,G),np.linspace(OMLO,OMHI,G))
Tg=surv(thg.ravel(),omg.ravel()); Qg=disc(Tg)
np.savez("data2.npz",tht=tht,omt=omt,Qtr=Qtr,thg=thg,omg=omg,Qg=Qg,Tg=Tg)
SCALE=np.array([1,1,1,1.0])
def X(th,om): 
    z=np.zeros(len(th)); return torch.tensor(np.stack([z,z,th,om],1)*SCALE,dtype=torch.float32)
def make(h):
    return nn.Sequential(nn.Linear(4,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2))
def train(h,steps,seed=0,bs=64,lr=1e-3,log_at=()):
    torch.manual_seed(seed); net=make(h); opt=torch.optim.Adam(net.parameters(),lr=lr)
    Xt=X(tht,omt); Yt=torch.tensor(Qtr,dtype=torch.float32); g=torch.Generator().manual_seed(seed)
    snaps={}
    for k in range(1,steps+1):
        idx=torch.randint(0,Ntr,(bs,),generator=g)
        loss=((net(Xt[idx])-Yt[idx])**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if k in log_at: snaps[k]={n:p.detach().clone() for n,p in net.state_dict().items()}
    return net,snaps
def predict(net,th,om):
    with torch.no_grad(): return net(X(th,om)).numpy()
res={}
t0=time.time()
nets={}
for h,sc in [(16,1),(64,1),(256,1),(64,"norm")]:
    SCALE=np.array([1,1,1,1.0]) if sc==1 else np.array([1/2.4,1,1/THR,1/2.5])
    net,snaps=train(h,30000,log_at=(1000,5000,30000))
    tag=f"{h}" if sc==1 else f"{h}norm"
    torch.save({"final":net.state_dict(),"snaps":snaps,"scale":SCALE},f"net{tag}.pt")
    print("trained",h,round(time.time()-t0,1),flush=True)
