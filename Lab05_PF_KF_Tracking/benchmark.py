"""Reproducible headless runs and bounded one-factor-at-a-time capacity tests.

Examples:
  python benchmark.py --steps 100 --seeds 0 1 2
  python benchmark.py --sweep --steps 100 --seeds 0 1 2
  python benchmark.py --agents 20 --size 40 --particles 100000 --steps 100
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from core import Settings, Simulation, CSV_COLUMNS


def run(settings):
    start=time.perf_counter();sim=Simulation(settings)
    setup=time.perf_counter()-start
    for _ in range(settings.steps):sim.step()
    truth=np.array([sim.grid.coords[sim.starts]]+[r['truth'] for r in sim.records])
    moving=np.any(np.diff(truth,axis=0)!=0,axis=2)
    hub_visitors=int(np.any(np.all(truth==sim.grid.coords[sim.grid.hub],axis=2),axis=0).sum())
    visited=[set(map(tuple,truth[:,a])) for a in range(settings.agents)]
    shared=set()
    for a in range(settings.agents):
        for b in range(a+1,settings.agents):shared.update(visited[a]&visited[b])
    rows=[]
    for method,score in sim.summary().items():
        hits=np.array([r['methods'][method]['hit'] for r in sim.records])
        moving_accuracy=float(100*hits[moving].mean()) if moving.any() else None
        rows.append(dict(**asdict(settings),method=method,
            obstacle_actual_pct=sim.grid.obstacle_percent,accuracy_pct=float(score['accuracy']),
            moving_accuracy_pct=moving_accuracy,association_pct=float(score['association']),
            mean_error_pct=float(score['error']),mean_filter_ms=float(score['ms']),
            setup_seconds=setup,shared_visited_cells=len(shared),movement_pct=float(100*moving.mean()),hub_visitors=hub_visitors,
            pass_90=bool(score['accuracy']>=90)))
    return rows,sim


def sweep_cases(base):
    cases=[('baseline',base)]
    for key,values in [('size',[12,32,48,64]),('agents',[2,12,24,48,100]),
                       ('sensor',[.1,.3,.5,.8]),('motion',[0,.2,.3,.5]),
                       ('particles',[500,20000,100000])]:
        for value in values:
            cases.append((key,replace(base,**{key:value})))
    return cases


def summarize(rows):
    groups={}
    for row in rows:
        key=(row['axis'],row['method'],row['agents'],row['size'],row['sensor'],
             row['motion'],row['particles'])
        groups.setdefault(key,[]).append(row)
    result=[]
    for key,group in groups.items():
        first=group[0]
        result.append(dict(axis=key[0],method=key[1],agents=key[2],size=key[3],
            sensor=key[4],motion=key[5],particles=key[6],seeds=[r['seed'] for r in group],
            mean_accuracy_pct=float(np.mean([r['accuracy_pct'] for r in group])),
            minimum_accuracy_pct=min(r['accuracy_pct'] for r in group),
            all_seeds_pass_90=all(r['pass_90'] for r in group),
            mean_filter_ms=float(np.mean([r['mean_filter_ms'] for r in group])),
            minimum_hub_visitors=min(r['hub_visitors'] for r in group)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep',action='store_true')
    parser.add_argument('--agents',type=int,default=6)
    parser.add_argument('--size',type=int,default=20)
    parser.add_argument('--particles',type=int,default=2000)
    parser.add_argument('--steps',type=int,default=100)
    parser.add_argument('--sensor',type=float,default=.20)
    parser.add_argument('--motion',type=float,default=.10)
    parser.add_argument('--obstacles',type=float,default=28.)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    parser.add_argument('--output',type=Path,default=Path('results'))
    args=parser.parse_args()
    base=Settings(agents=args.agents,size=args.size,particles=args.particles,
                  steps=args.steps,sensor=args.sensor,motion=args.motion,obstacles=args.obstacles)
    base.validate()
    cases=sweep_cases(base) if args.sweep else [('baseline',base)]
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    rows=[];first_sim=None
    for axis,config in cases:
        for seed in args.seeds:
            run_rows,sim=run(replace(config,seed=seed))
            if first_sim is None:first_sim=sim
            for row in run_rows:row['axis']=axis
            rows.extend(run_rows)
            print(f'{axis}: grid={config.size}, N={config.agents}, σ={config.sensor}, '
                  f'motion={config.motion}, P={config.particles}, seed={seed}: '+
                  ' / '.join(f"{r['method']} {r['accuracy_pct']:.1f}%" for r in run_rows),flush=True)
        # Checkpoint after each configuration, so long sweeps remain useful if stopped.
        with (output/'benchmark.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (output/'summary.json').write_text(json.dumps(summarize(rows),indent=2),encoding='utf-8')
    with (output/'example_live_data.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(CSV_COLUMNS);w.writerows(first_sim.rows())
    print(f'Saved {output.resolve()}. Maxima are limited to tested values, not universal limits.')


if __name__=='__main__':main()
