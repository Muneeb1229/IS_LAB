"""Exact joint HMM; arrays are [hypothesis, slot A cell, slot B cell]."""
import numpy as np
from config import H

def normalise(x):
    s = x.sum()
    if not np.isfinite(s) or s <= 0:
        # Defensive fallback, not used for positive sensor noise and valid T.
        x = np.maximum(np.nan_to_num(x), np.finfo(float).tiny)
        s = x.sum()
    return x/s

def prior(n):
    # Both starts are unknown independently, including same-cell starts.
    return np.full((2,n,n), 1/(2*n*n))

def likelihood(O, obs):
    a,b = O[list(obs)]
    return np.array([np.outer(a,b),np.outer(b,a)])

def forward_filter_step(F, L, transitions=None, h=H):
    if transitions is None:
        pred = F
    else:
        A,B = transitions
        # Independence gives two small matrix products, never an n² x n² matrix.
        mixed = np.einsum('vw,vab->wab',np.asarray(h),F)
        pred = np.array([A.T @ f @ B for f in mixed])
    # Prediction advances dynamics; likelihood incorporates new evidence;
    # normalisation prevents exponential decay of floating point mass.
    return normalise(pred*L)

def backward_step(beta, Lnext, transitions, h=H):
    A,B = transitions
    weighted = beta*Lnext
    pulled = np.array([A @ f @ B.T for f in weighted])
    return normalise(np.einsum('vw,wab->vab',np.asarray(h),pulled))

def smooth(filters, likelihoods, transitions, h=H, lag=None):
    # Future observations revise past beliefs; forward filtering is reused.
    out = []
    for k in range(len(filters)):
        end = len(filters)-1 if lag is None else min(len(filters)-1,k+lag)
        beta = np.ones_like(filters[0])
        for i in range(end,k,-1):
            beta = backward_step(beta,likelihoods[i],transitions[i],h)
        out.append(normalise(filters[k]*beta))
    return out

def smooth_full(filters, likelihoods, transitions, h=H):
    beta = np.ones_like(filters[0]); out = [None]*len(filters)
    for k in range(len(filters)-1,-1,-1):
        out[k] = normalise(filters[k]*beta)
        if k:
            beta = backward_step(beta,likelihoods[k],transitions[k],h)
    return out

def log(x):
    with np.errstate(divide='ignore'):
        return np.log(x)

def viterbi_prefix(likelihoods, transitions, h=H):
    """Two-stage max-plus contraction O(n³), plus binary hypothesis mixing.

    Re-run on each observed prefix: decoding a future full run would leak data
    into the current path-accuracy curve. Ties use deterministic numpy argmax.
    """
    n = likelihoods[0].shape[1]
    score = log(prior(n))+log(likelihoods[0]); pointers = []
    for t in range(1,len(likelihoods)):
        A,B = map(log,transitions[t]); lh = log(np.asarray(h))
        candidate = score[:,None,:,:]+lh[:,:,None,None]
        pw = candidate.argmax(axis=0)  # new w, old a, old b
        mixed = candidate.max(axis=0)
        nxt = np.empty_like(score); ptr = np.empty((2,n,n,3),dtype=np.int32)
        for w in range(2):
            c = mixed[w][:,:,None]+B[None,:,:]  # old a,old b,new b
            pb = c.argmax(axis=1); val = c.max(axis=1)
            c2 = val[:,None,:]+A[:,:,None]     # old a,new a,new b
            pa = c2.argmax(axis=0)
            nxt[w] = c2.max(axis=0)
            aa,bb = np.indices((n,n)); ob = pb[pa,bb]
            ptr[w,:,:,0] = pw[w,pa,ob]
            ptr[w,:,:,1] = pa
            ptr[w,:,:,2] = ob
        score = nxt+log(likelihoods[t]); score -= score.max()
        pointers.append(ptr)
    node = tuple(np.unravel_index(score.argmax(),score.shape)); path = [node]
    for ptr in pointers[::-1]:
        node = tuple(ptr[node]); path.append(node)
    return np.array(path[::-1])

def marginals(F):
    return F.sum(axis=(0,2)),F.sum(axis=(0,1)),F.sum(axis=(1,2))

def stable_argmax(p):
    """Treat numerical roundoff at mathematical ties as a deterministic tie."""
    return int(np.flatnonzero(np.isclose(p,p.max(),rtol=1e-12,atol=1e-15))[0])

def estimates(beliefs, maze, expected=False):
    positions=[]; ws=[]; probs=[]
    for F in beliefs:
        a,b,w = marginals(F)
        positions.append([a@maze.coords,b@maze.coords] if expected else maze.coords[[stable_argmax(a),stable_argmax(b)]])
        ws.append(stable_argmax(w)); probs.append(w)
    return np.array(positions),np.array(ws),np.array(probs)

def alignment(estimated, truth):
    hits = [np.all(estimated[:,::(-1 if s else 1)]==truth,axis=2).sum() for s in (0,1)]
    return int(hits[1]>hits[0])

def metrics(positions, ws, truth, true_w, swap, error_scale=1):
    positions = positions[:,::-1] if swap else positions
    ws = ws ^ swap
    hit = np.all(positions==truth,axis=2)
    denom = np.arange(1,len(hit)+1)
    return dict(positions=positions,w=ws,error=np.abs(positions-truth).sum(axis=2)*error_scale,
                accuracy=hit.cumsum(axis=0)/denom[:,None],
                hypothesis=(ws==true_w).cumsum()/denom,
                jumps=(np.abs(np.diff(positions,axis=0)).sum(axis=2)>1+1e-8).sum(axis=0))

def cardinal_plot_path(positions):
    """Break impossible estimate connections; never invent intermediate motion."""
    out=[]
    for i,p in enumerate(positions):
        if i:
            delta=np.abs(p-positions[i-1])
            if np.count_nonzero(delta>1e-8)>1 or delta.sum()>1+1e-8:
                out.append([np.nan,np.nan])
        out.append(p)
    return np.asarray(out)

def error_percentage_scale(maze):
    """100% is the greatest Manhattan separation of two free maze cells."""
    diameter=np.abs(maze.coords[:,None,:]-maze.coords[None,:,:]).sum(axis=2).max()
    return 100.0/max(1,float(diameter))
