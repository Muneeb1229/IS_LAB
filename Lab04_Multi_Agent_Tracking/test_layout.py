"""Headless regressions for the display issues in the supplied screenshots."""
import unittest
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from gui import App
from demo import Value,Table
from model import Maze,generate_run
from experiments import analyse

class LayoutTests(unittest.TestCase):
    def app(self,width=9,height=6):
        app=App.__new__(App);app.maze=Maze();app.data=None;app.t=0
        app.figures={};app.canvases={}
        for name in ('Live Run','Hypothesis','Metrics','Sensor Model Explorer'):
            fig=Figure(figsize=(width,height),layout='constrained')
            app.figures[name]=fig;app.canvases[name]=FigureCanvasAgg(fig)
        app.god=Value(False);app.vars={'Sensor ε':Value('.1')}
        app.locations=[(0,0),(0,3),(3,12),(3,15)];app.scenario=Value('Test')
        app.truthshow=Value(True);app.heat=Value(True)
        app.show={n:Value(True) for n in ('Filter','Smooth','Viterbi')}
        app.table=Table();app.status=Value('');app.history=[]
        return app
    def test_endpoint_selection_and_random_sync(self):
        app=self.app()
        app.cell_choices={str(tuple(map(int,c))):tuple(map(int,c)) for c in app.maze.coords}
        app.endpoint_vars=[Value(str(cell)) for cell in app.locations]
        class Label:
            def configure(self,**kwargs):pass
        app.location=Label();resets=[];app.reset=lambda:resets.append(True)
        app.endpoint_vars[0].set('(0, 2)');app.select_endpoints()
        self.assertEqual(app.locations[0],(0,2));self.assertEqual(app.scenario.get(),'Custom')
        app.random_scenario()
        for var,cell in zip(app.endpoint_vars,app.locations):
            self.assertIn(cell,app.maze.index);self.assertEqual(var.get(),str(tuple(map(int,cell))))
        self.assertEqual(len(resets),2)
    def test_half_sensor_noise_and_settings_limit(self):
        from model import build_sensor_vectors
        import numpy as np
        app=self.app()
        np.testing.assert_allclose(build_sensor_vectors(app.maze,.5),1/16)
        app.vars={k:Value(str(v)) for k,v in {
            'Motion ε':.3,'Sensor ε':.5,'Assumed motion ε':.3,'Assumed sensor ε':.5,
            'Max steps':42,'Seed':7,'Speed ms':300,'MC runs':2,
            'Lag (blank = full)':'','H stay probability':.5}.items()}
        app.known=Value(False);app.expected=Value(False)
        values,options,*_=app.settings()
        self.assertEqual(values['Sensor ε'],.5);self.assertEqual(options['eps_s'],.5)
        app.vars['Motion ε'].set('.5')
        with self.assertRaises(ValueError):app.settings()
    def test_hypothesis_prior_and_first_observation(self):
        app=self.app();app.draw_hypothesis()
        ax=app.figures['Hypothesis'].axes[0]
        self.assertEqual(len(ax.lines),2)
        for line in ax.lines:self.assertEqual(line.get_ydata()[0],.5)
        records=generate_run(app.maze,[0,10],[20,30],1)
        app.data=analyse(app.maze,records);app.t=1;app.draw_hypothesis()
        for line in app.figures['Hypothesis'].axes[0].lines:
            self.assertEqual(len(line.get_xdata()),1)
            self.assertNotEqual(line.get_marker(),'None')
    def test_sensor_description_above_table_at_two_sizes(self):
        for width,height in ((8,6),(12,8)):
            app=self.app(width,height);app.sensor(app.maze.index[(1,8)])
            fig=app.figures['Sensor Model Explorer'];fig.canvas.draw()
            info,table_axis=fig.axes[1:3]
            renderer=fig.canvas.get_renderer()
            description=info.texts[0].get_window_extent(renderer)
            table=list(table_axis.tables)[0].get_window_extent(renderer)
            self.assertGreater(description.y0,table.y1)
    def test_live_comparison_errors_and_hypotheses(self):
        import numpy as np
        app=self.app()
        records=generate_run(app.maze,[0,10],[20,30],6,seed=12)
        for expected in (False,True):
            for count in (1,len(records)):
                app.data=analyse(app.maze,records[:count],expected=expected)
                rows=app.comparison_rows()
                self.assertEqual(len(rows),3*count)
                for row in rows:
                    self.assertEqual(len(row),len(App.comparison_columns))
                    i=row[0]-1;m=app.data['methods'][row[1]]
                    from inference import error_percentage_scale
                    error=np.abs(m['positions'][i]-app.data['truth'][i]).sum(axis=1)*error_percentage_scale(app.maze)
                    np.testing.assert_allclose(row[6:8],error,atol=.0005)
                    self.assertEqual(row[8],'XY'[m['w'][i]])
                    self.assertEqual(row[9],str(bool(m['w'][i]==0)))
                    self.assertEqual(row[10],str(bool(m['w'][i]==records[i]['w'])))
                for row in app.table_rows():
                    self.assertEqual(len(row),len(App.detail_columns))
                    self.assertNotIn('hidden',row)
        app.data['true_w'][0]=1
        app.data['methods']['Smooth']['w'][0]=1
        self.assertEqual(app.comparison_rows()[1][-3:],['Y','False','True'])

    def test_live_table_refresh_and_clear(self):
        app=self.app()
        class LiveTable:
            def __init__(self):self.rows={};self.last=None
            def get_children(self):return list(self.rows)
            def delete(self,*ids):
                for i in ids:del self.rows[i]
            def insert(self,*args,values,tags):
                key=str(len(self.rows));self.rows[key]=(values,tags);return key
            def see(self,item):self.last=item
        app.live_table=LiveTable()
        records=generate_run(app.maze,[0,10],[20,30],3)
        app.data=analyse(app.maze,records)
        app.fill_live_table()
        self.assertEqual(len(app.live_table.rows),3*len(records))
        self.assertIsNotNone(app.live_table.last)
        app.data=None;app.fill_live_table()
        self.assertEqual(app.live_table.rows,{})

    def test_summary_distinguishes_latest_and_whole_path(self):
        import numpy as np
        from config import SCENARIOS
        app=self.app()
        ids=[app.maze.index[x] for x in SCENARIOS['Overlapping']]
        records=generate_run(app.maze,[ids[0],ids[2]],[ids[1],ids[3]],42,.3,.1,0)
        app.data=analyse(app.maze,records,eps_m=.3);app.t=len(records)
        methods=app.data['methods']
        np.testing.assert_allclose(methods['Filter']['error'][-1],methods['Smooth']['error'][-1])
        self.assertFalse(np.allclose(methods['Filter']['error'].mean(axis=0),
                                     methods['Viterbi']['error'].mean(axis=0)))
        app.redraw()
        cells=list(app.figures['Live Run'].axes[2].tables)[0].get_celld()
        for row,name in enumerate(('Filter','Smooth','Viterbi'),1):
            error=methods[name]['error']
            self.assertEqual(cells[row,1].get_text().get_text(),f"{error[-1,0]:.2f}%")
            self.assertEqual(cells[row,3].get_text().get_text(),f"{error[:,0].mean():.2f}%")
            self.assertEqual(cells[row,4].get_text().get_text(),f"{error[:,1].mean():.2f}%")

    def test_no_error_annotations_on_maze(self):
        app=self.app();records=generate_run(app.maze,[0,10],[20,30],4)
        app.data=analyse(app.maze,records);app.t=len(records)
        app.redraw();fig=app.figures['Live Run'];fig.canvas.draw()
        self.assertEqual(len(fig.axes[1].texts),0)
        self.assertEqual(len(fig.axes[2].tables),1)
        self.assertEqual(len(list(fig.axes[2].tables)[0].get_celld()),32)

if __name__=='__main__':unittest.main(verbosity=2)
