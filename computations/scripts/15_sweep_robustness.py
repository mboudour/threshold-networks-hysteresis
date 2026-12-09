#!/usr/bin/env python3
"""Robustness check of the hysteresis sweeps (Section 4.4): residuals and step-size halving."""
import sys; sys.path.insert(0,'.')
import numpy as np
from model import GammaThreshold
from networks import *
d=GammaThreshold(); b=6.0
def sweep(A,lab,k,th,du,T):
    W=scaled_matrix(A,lab,k); theta=np.asarray(th)[lab]
    us=np.round(np.arange(-1.2,1.6+1e-9,du),6); x=np.zeros(len(lab)); out={}; maxres=0; ext=0
    for dirn,g in (('up',us),('down',us[::-1])):
        m=[]
        for u in g:
            x=relax(x,u,b,W,d,theta,T=T)
            r=residual(x,u,b,W,d,theta)
            while r>1e-9:
                x=relax(x,u,b,W,d,theta,T=2000); r2=residual(x,u,b,W,d,theta); ext+=1
                if r2>=r*0.9: break
                r=r2
            maxres=max(maxres,r); m.append(x.mean())
        m=np.array(m); idx=np.flatnonzero(abs(np.diff(m))>0.05); out[dirn]=[round(g[i+1],4) for i in idx]
    return out,maxres,ext
A,lab=synthetic_sbm(); Ak,labk,_=karate_network()
import pandas as pd; rows=[]
for name,AA,LL,th in [('syn',A,lab,(-0.2,0,0.2)),('kar',Ak,labk,(-0.2,0.2))]:
    for k in [0.1,1.0]:
        for du,T in [(0.005,200),(0.0025,400)]:
            o,mr,ext=sweep(AA,LL,k,th,du,T); print(name,k,du,T,o,'maxres %.1e'%mr,'extended',ext,flush=True)
            rows.append({'network':name,'kappa':k,'du':du,'T':T,'up_jumps':' '.join(f'{v:.4f}' for v in o['up']),'down_jumps':' '.join(f'{v:.4f}' for v in o['down']),'max_residual':mr,'extensions':ext})
pd.DataFrame(rows).to_csv('../outputs/sweep_robustness.csv',index=False)
