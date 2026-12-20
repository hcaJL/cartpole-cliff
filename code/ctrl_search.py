import numpy as np, gymnasium as gym, itertools
env=gym.make("CartPole-v1")
u=env.unwrapped
print("thr",u.theta_threshold_radians,u.x_threshold,u.tau,u.kinematics_integrator)
def run(k,seed):
    s,_=env.reset(seed=seed); n=0
    while True:
        a=int(np.dot(k,s)>0); s,r,te,tr,_=env.step(a); n+=1
        if te or tr: return n
best=None
for k in itertools.product([0.0,0.5,1.0],[0.5,1.0,2.0],[5,10,20],[1,2,4]):
    sc=np.mean([run(k,i) for i in range(20)])
    if best is None or sc>best[0]: best=(sc,k)
print(best)
