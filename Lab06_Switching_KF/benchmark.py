"""Run: python benchmark.py. Writes all Q multipliers and sensor-quality variants."""
from pathlib import Path
import json
from model import Experiment,export
def main():
    rows=[]
    for k in [1,10,100]:
        for r in [1,2,4,8]:
            e=Experiment(k,r).finish()
            export(e,Path('results')/f'Q{k}_R{r}')
            rows.append(dict(Q_std_multiplier=k,R_covariance_factor=r,**e.metrics()))
    Path('results/summary.json').write_text(json.dumps(rows,indent=2))
    print('Saved 12 experiments under results/. Seed=7; no performance guarantee.')
if __name__=='__main__':main()
