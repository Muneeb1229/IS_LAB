"""Prefix analysis and cancellable batch experiments (no Tk calls here)."""
import numpy as np
from model import build_sensor_vectors, system_transition, generate_run
from inference import (prior,likelihood,forward_filter_step,smooth_full,smooth,
                       viterbi_prefix,estimates,alignment,metrics,error_percentage_scale)
from config import H

def analyse(maze,records,eps_m=.1,eps_s=.1,known=False,lag=None,expected=False,h=H):
    O=build_sensor_vectors(maze,eps_s); T=system_transition(maze,eps_m)
    Fs=[]; Ls=[]; Ts=[]; F=prior(maze.n)
    for i,r in enumerate(records):
        pair = tuple(system_transition(maze,eps_m,c) for c in r['commands']) if known and i else (T,T)
        L=likelihood(O,r['obs']); F=forward_filter_step(F,L,pair if i else None,h)
        Fs.append(F); Ls.append(L); Ts.append(pair)
    S=smooth_full(Fs,Ls,Ts,h) if lag is None else smooth(Fs,Ls,Ts,h,lag)
    V=viterbi_prefix(Ls,Ts,h)
    truth=maze.coords[np.array([r['state'] for r in records])]
    true_w=np.array([r['w'] for r in records])
    vp=maze.coords[V[:,1:]]
    swap=alignment(vp,truth)  # one global permutation for the entire prefix
    result={}
    for name,beliefs in [('Filter',Fs),('Smooth',S)]:
        p,w,prob=estimates(beliefs,maze,expected)
        result[name]=metrics(p,w,truth,true_w,swap,error_percentage_scale(maze))
        result[name]['prob']=prob[:,::-1] if swap else prob
    result['Viterbi']=metrics(vp,V[:,0],truth,true_w,swap,error_percentage_scale(maze))
    return dict(methods=result, filters=Fs, smoothed=S, truth=truth,true_w=true_w,
                records=records,swap=swap)

def monte_carlo(maze,starts,goals,runs,steps,true_eps_m,true_eps_s,seed,cancel,progress,**options):
    """Curves use each prefix's Viterbi, not a truncated full-run decode."""
    sums={}; counts=np.zeros(steps)
    for run in range(runs):
        records=generate_run(maze,starts,goals,steps,true_eps_m,true_eps_s,seed+run,Hgen=options.get("h"))
        for t in range(1,len(records)+1):
            if cancel.is_set():
                return {k:np.divide(v,counts,out=np.full_like(v,np.nan),where=counts>0) for k,v in sums.items()},counts
            data=analyse(maze,records[:t],**options)
            counts[t-1]+=1
            for name,m in data['methods'].items():
                for key in ('error','accuracy','hypothesis'):
                    val=np.asarray(m[key][-1]).mean()
                    sums.setdefault(name+' '+key,np.zeros(steps))[t-1]+=val
        progress(run+1,runs)
    return {k:np.divide(v,counts,out=np.full_like(v,np.nan),where=counts>0) for k,v in sums.items()},counts
