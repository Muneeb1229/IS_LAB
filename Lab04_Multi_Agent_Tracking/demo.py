"""Reproducible headless examples; also exercise the actual GUI plot functions."""
from pathlib import Path
import csv,json,time,threading
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from model import Maze,generate_run
from experiments import analyse,monte_carlo
from config import SCENARIOS
from gui import App

class Value:
    def __init__(self,x):self.x=x
    def get(self):return self.x
    def set(self,x):self.x=x
class Table:
    def get_children(self):return []
    def delete(self,*args):pass
    def insert(self,*args,**kwargs):pass

def main():
    folder=Path(__file__).parent/'examples';folder.mkdir(exist_ok=True)
    maze=Maze();loc=SCENARIOS['Overlapping'];ids=[maze.index[x] for x in loc]
    # Choose a seed with 42 observations, avoiding early-goal termination.
    for seed in range(100):
        records=generate_run(maze,[ids[0],ids[2]],[ids[1],ids[3]],42,.3,.1,seed)
        if len(records)==42:break
    start=time.perf_counter();history=[]
    for t in range(1,len(records)+1):
        data=analyse(maze,records[:t],eps_m=.3)
        history.append({n:{k:np.asarray(m[k][-1]).mean() for k in ('error','accuracy','hypothesis')} for n,m in data['methods'].items()})
    elapsed=time.perf_counter()-start
    # Use real GUI plotting code with display-free canvas and tiny widget stubs.
    app=App.__new__(App);app.maze=maze;app.locations=list(loc);app.scenario=Value('Overlapping')
    app.t=len(records);app.data=data;app.records=records;app.history=history
    app.truthshow=Value(True);app.heat=Value(True);app.god=Value(True)
    app.show={n:Value(n=='Viterbi') for n in data['methods']};app.status=Value('');app.table=Table()
    app.vars={'Sensor ε':Value('.1')};app.figures={};app.canvases={}
    for name in ('Live Run','Hypothesis','Metrics','Sensor Model Explorer'):
        fig=Figure(figsize=(13,8),layout='constrained');app.figures[name]=fig;app.canvases[name]=FigureCanvasAgg(fig)
    app.redraw();app.sensor(0)
    for name,fig in app.figures.items():fig.savefig(folder/(name.lower().replace(' ','_')+'.png'),dpi=130)
    columns=App.detail_columns
    with (folder/'hypothesis_table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(app.table_rows())
    curves,counts=monte_carlo(maze,[ids[0],ids[2]],[ids[1],ids[3]],2,8,.1,.1,7,threading.Event(),lambda a,b:None)
    assert np.all(counts==2)
    summary=dict(free_cells=maze.n,joint_states=2*maze.n**2,initial_each_cell_probability=1/maze.n,
                 initial_each_joint_state_probability=1/(2*maze.n**2),seed=seed,steps=len(records),
                 all_prefix_seconds=elapsed,seconds_per_prefix=elapsed/len(records),
                 final_alignment='swapped' if data['swap'] else 'direct',
                 max_hypothesis_deviation_from_half=float(np.max(np.abs(data['methods']['Filter']['prob']-.5))),
                 final_metrics={n:{'error_A_B':m['error'][-1].tolist(),'path_accuracy_A_B':m['accuracy'][-1].tolist(),
                    'hypothesis_accuracy':float(m['hypothesis'][-1]),'jumps_A_B':m['jumps'].tolist()} for n,m in data['methods'].items()})
    (folder/'validation_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
