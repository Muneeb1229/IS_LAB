"""Reference 12-state affine switching model and IMM approximation to SKF."""
import json
from pathlib import Path
import numpy as np

NAMES=['x','y','z','vx','vy','vz','phi','theta','psi','p','q','r']
UNITS=['m']*3+['m/s']*3+['rad']*3+['rad/s']*3
MODES=['H','F','T','C']
DT=.1
TRANSITION=np.array([[.90,.08,.01,.01],[.05,.90,.04,.01],
                     [.03,.04,.90,.03],[.05,.02,.03,.90]])
SIGMA=np.array([
 [.002,.002,.002,.02,.02,.02,.001,.001,.002,.005,.005,.005],
 [.003,.003,.003,.04,.03,.03,.002,.003,.003,.008,.008,.008],
 [.003,.003,.003,.04,.04,.03,.003,.003,.004,.01,.01,.015],
 [.003,.003,.003,.03,.03,.05,.002,.002,.003,.008,.008,.008]])
INITIAL=np.array([0.,0,2,0,0,0,0,0,0,0,0,0])
PRIOR=np.diag(np.array([.5,.5,.3,.2,.2,.2,.05,.05,.05236,.05,.05,.05])**2)
SCHEDULE=np.repeat([0,1,2,3,0],[30,40,30,30,30])

def default_sensors():
    h=np.eye(12)[[0,1,2,8]]
    return {m:dict(H=h.tolist(),std=[.5,.5,.3,.05236]) for m in MODES}

def validate_sensors(config):
    for m in MODES:
        h=np.asarray(config[m]['H'],float);sd=np.asarray(config[m]['std'],float)
        if h.shape!=(4,12) or sd.shape!=(4,) or not np.isfinite(h).all() or not np.isfinite(sd).all() or np.any(sd<=0):
            raise ValueError(f'{m}: H must be finite 4×12; std must contain four positive numbers.')
    return config

def models(multiplier=1.,r_factor=1.,sensors=None):
    if not np.isfinite(multiplier) or not 1<=multiplier<=100:raise ValueError('Q multiplier must be 1–100.')
    if r_factor not in (1,2,4,8):raise ValueError('Sensor covariance factor must be 1, 2, 4 or 8.')
    sensors=validate_sensors(sensors or default_sensors());out=[]
    for i,(alpha,beta) in enumerate(zip([.98,.995,.99,.995],[.8,.9,.97,.9])):
        f=np.eye(12);f[:3,3:6]=DT*np.eye(3)
        f[3:6,3:6]=alpha*np.eye(3);f[3,7]=9.81*DT;f[4,6]=-9.81*DT
        f[6:9,9:12]=DT*np.eye(3);f[9:12,9:12]=beta*np.eye(3)
        b=np.zeros(12)
        if i==1:b[3]=.12
        if i==2:b[11]=.06
        if i==3:b[5]=.10
        h=np.asarray(sensors[MODES[i]]['H'],float)
        r=np.diag(np.asarray(sensors[MODES[i]]['std'],float)**2)*r_factor
        out.append((f,b,np.diag((SIGMA[i]*multiplier)**2),h,r))
    return out

def update(x,p,z,model):
    f,b,q,h,r=model
    xp=f@x+b;pp=f@p@f.T+q
    innovation=z-h@xp;s=h@pp@h.T+r
    chol=np.linalg.cholesky(s)
    whitened=np.linalg.solve(chol,innovation)
    log_likelihood=-.5*(len(z)*np.log(2*np.pi)+2*np.log(np.diag(chol)).sum()+whitened@whitened)
    k=np.linalg.solve(s,h@pp).T
    x=xp+k@innovation
    a=np.eye(12)-k@h
    p=a@pp@a.T+k@r@k.T
    return x,(p+p.T)/2,float(log_likelihood)

class OrdinaryKF:
    def __init__(self,model):
        self.model=model;self.x=INITIAL.copy();self.p=PRIOR.copy()
    def step(self,z):
        self.x,self.p,_=update(self.x,self.p,z,self.model)
        return self.x.copy()

class SwitchingKF:
    """IMM with four Gaussian branches; not exponential exact switching inference."""
    def __init__(self,model_bank):
        self.models=model_bank
        self.x=np.tile(INITIAL,(4,1));self.p=np.tile(PRIOR,(4,1,1))
        self.mu=np.full(4,.25)
    def step(self,z):
        c=self.mu@TRANSITION
        mixing=self.mu[:,None]*TRANSITION/c[None,:]
        xs=[];ps=[];ll=[]
        for j,model in enumerate(self.models):
            x=mixing[:,j]@self.x
            diff=self.x-x
            p=np.einsum('i,ijk->jk',mixing[:,j],self.p)+np.einsum('i,ij,ik->jk',mixing[:,j],diff,diff)
            xx,pp,l=update(x,p,z,model);xs.append(xx);ps.append(pp);ll.append(l)
        self.x=np.asarray(xs);self.p=np.asarray(ps)
        log_w=np.log(c)+ll;w=np.exp(log_w-np.max(log_w));self.mu=w/w.sum()
        estimate=self.mu@self.x
        diff=self.x-estimate
        self.covariance=np.einsum('i,ijk->jk',self.mu,self.p)+np.einsum('i,ij,ik->jk',self.mu,diff,diff)
        return estimate,self.mu.copy()

class Experiment:
    def __init__(self,multiplier=1,r_factor=1,seed=7,sensors=None):
        self.multiplier=float(multiplier);self.r_factor=int(r_factor);self.seed=int(seed)
        if self.seed<0:raise ValueError('Seed must be nonnegative.')
        self.sensors=validate_sensors(sensors or default_sensors())
        self.models=models(self.multiplier,self.r_factor,self.sensors)
        self.kf=OrdinaryKF(self.models[0]);self.skf=SwitchingKF(self.models)
        streams=np.random.SeedSequence(self.seed).spawn(2)
        self.motion_rng,self.sensor_rng=map(np.random.default_rng,streams)
        self.state=INITIAL.copy();self.records=[]
    def step(self):
        t=len(self.records)
        if t>=len(SCHEDULE):return None
        s=int(SCHEDULE[t]);f,b,q,h,r=self.models[s]
        self.state=f@self.state+b+self.motion_rng.normal(size=12)*np.sqrt(np.diag(q))
        z=h@self.state+self.sensor_rng.normal(size=4)*np.sqrt(np.diag(r))
        # Only measurements reach either filter. True mode is evaluation-only.
        kf=self.kf.step(z);skf,prob=self.skf.step(z)
        record=dict(t=t,time=t*DT,truth=self.state.copy(),mode=s,z=z,
                    KF=kf,SKF=skf,prob=prob,chosen=int(prob.argmax()))
        self.records.append(record);return record
    def finish(self):
        while self.step() is not None:pass
        return self
    def metrics(self):
        if not self.records:return {}
        truth=np.array([r['truth'] for r in self.records])
        result={name:np.sqrt(np.mean((np.array([r[name] for r in self.records])-truth)**2,axis=0)).tolist() for name in ('KF','SKF')}
        result['mode_accuracy_pct']=100*float(np.mean([r['mode']==r['chosen'] for r in self.records]))
        delays=[]
        for start in (30,70,100,130):
            if start>=len(self.records):continue
            end=next((i for i in (30,70,100,130,160) if i>start),160)
            found=next((r['t']-start for r in self.records[start:end] if r['chosen']==r['mode']),None)
            delays.append(dict(switch_time_s=start*DT,new_mode=MODES[int(SCHEDULE[start])],
                               delay_steps=found,delay_seconds=None if found is None else found*DT))
        result['detection_delays']=delays
        return result

def export(experiment,folder):
    import csv
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    columns=['step','time_s','true_mode','estimated_mode']+[f'{kind}_{n}' for kind in ('true','KF','SKF') for n in NAMES]+['sensor_1','sensor_2','sensor_3','sensor_4']+[f'P_{m}' for m in MODES]
    with (folder/'data.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(columns)
        for r in experiment.records:
            w.writerow([r['t']+1,r['time'],MODES[r['mode']],MODES[r['chosen']],*r['truth'],*r['KF'],*r['SKF'],*r['z'],*r['prob']])
    report=dict(Q_std_multiplier=experiment.multiplier,R_covariance_factor=experiment.r_factor,
                seed=experiment.seed,sensors=experiment.sensors,metrics=experiment.metrics())
    (folder/'results.json').write_text(json.dumps(report,indent=2))
    with (folder/'rmse.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['state','unit','KF_RMSE','SKF_RMSE'])
        metrics=experiment.metrics()
        if metrics:
            for i,n in enumerate(NAMES):w.writerow([n,UNITS[i],metrics['KF'][i],metrics['SKF'][i]])
