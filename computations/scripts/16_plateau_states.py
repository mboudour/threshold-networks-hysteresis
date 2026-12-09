#!/usr/bin/env python3
"""Block activities and stability on intermediate hysteresis plateaus (Section 4.4)."""
import sys; sys.path.insert(0,'.')
import numpy as np
from model import GammaThreshold
from networks import *
d=GammaThreshold(); b=6.0
import pandas as pd; rows=[]
for name,(A,lab),th in [('syn',synthetic_sbm(),(-0.2,0,0.2)),('kar',karate_network()[:2],(-0.2,0.2))]:
    W=scaled_matrix(A,lab,0.1); theta=np.asarray(th)[lab]; x=np.zeros(len(lab))
    us=np.round(np.arange(-1.2,1.6+1e-9,0.005),6); stops={'up':[0.68,0.85],'down':[-0.3,-0.5]}
    for dirn,g in (('up',us),('down',us[::-1])):
        for u in g:
            x=relax(x,u,b,W,d,theta,T=200)
            if any(abs(u-s)<1e-9 for s in stops[dirn]):
                rows.append({'network':name,'direction':dirn,'u':u,'block_means':' '.join(f'{x[lab==a].mean():.4f}' for a in range(lab.max()+1)),'max_within_block_span':max(x[lab==a].max()-x[lab==a].min() for a in range(lab.max()+1)),'spectral_abscissa':spectral_abscissa(x,u,b,W,d,theta),'residual':residual(x,u,b,W,d,theta)})
                print(name,dirn,u,'blocks',[round(x[lab==a].mean(),3) for a in range(lab.max()+1)],'min/max in block',[ (round(x[lab==a].min(),3),round(x[lab==a].max(),3)) for a in range(lab.max()+1)],'abscissa %.3f'%spectral_abscissa(x,u,b,W,d,theta),'res %.0e'%residual(x,u,b,W,d,theta))
pd.DataFrame(rows).to_csv('../outputs/plateau_states.csv',index=False)
