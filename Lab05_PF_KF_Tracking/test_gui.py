"""Headless regressions for the large-window controls and per-step tables."""
import unittest
from unittest.mock import Mock
from core import Settings,Simulation
from gui import App,hypothesis_rows,association_rows


class Value:
    def __init__(self,value):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class Table:
    def __init__(self):self.rows={}
    def get_children(self):return list(self.rows)
    def delete(self,*ids):
        for i in ids:del self.rows[i]
    def insert(self,*args,values,tags):
        key=str(len(self.rows));self.rows[key]=values;return key
    def see(self,key):pass


class GuiTests(unittest.TestCase):
    def app(self):
        app=App.__new__(App)
        app.sim=Simulation(Settings(particles=100,steps=3))
        for _ in range(3):app.sim.step()
        app.future=None;app.table=Table();app.hypotheses=Table()
        app.follow=Value(True);app.selected_step=Value('0');app.step_picker=Mock()
        app.drawn_steps=0;app.summary=Value('');app.status=Value('')
        app.redraw_live=Mock()
        return app

    def test_hypothesis_truth_and_correctness(self):
        app=self.app();r=app.sim.records[0]
        for row in hypothesis_rows(r):
            method=r['methods'][row[1]]
            self.assertEqual(row[3],str(bool(method['correct'].all())))
            for a,j in enumerate(method['chosen']):self.assertIn(f'r{j+1}→A{a+1}',row[2])
            for j,a in enumerate(r['sources']):self.assertIn(f'r{j+1}→A{a+1}',row[5])
        for row in association_rows(r):
            a=row[1]-1;method=r['methods'][row[2]]
            self.assertEqual(row[6],str(bool(method['correct'][a])))
            self.assertEqual(row[9],f"{method['error'][a]:.2f}")

    def test_history_appends_once_and_step_selection_persists(self):
        app=self.app();app.redraw();app.redraw()
        self.assertEqual(len(app.hypotheses.rows),6)
        self.assertEqual(app.selected_step.get(),'3')
        self.assertEqual(len(app.table.rows),12)
        app.selected_step.set('1');app.select_step();app.redraw()
        self.assertFalse(app.follow.get())
        self.assertTrue(all(r[0]==1 for r in app.table.rows.values()))
        app.follow.set(True);app.refresh_tables()
        self.assertTrue(all(r[0]==3 for r in app.table.rows.values()))

    def test_play_opens_window_and_pause_cancels_timer(self):
        app=App.__new__(App);app.playing=False;app.play_after=None
        app.root=Mock();app.open_live=Mock();app.step=Mock()
        app.play();app.open_live.assert_called_once();app.step.assert_called_once()
        app.play_after='timer';app.play()
        self.assertFalse(app.playing);app.root.after_cancel.assert_called_once_with('timer')
        app.advance_playback();self.assertEqual(app.step.call_count,1)

    def test_close_live_pauses_and_allows_reopen(self):
        app=App.__new__(App);app.root=Mock();app.playing=True;app.play_after=None
        window=app.live_window=Mock();app.live_canvas=Mock()
        app.close_live();window.destroy.assert_called_once()
        self.assertFalse(app.playing);self.assertIsNone(app.live_window)

    def test_comparison_graph_matches_summary(self):
        from gui import draw_comparison
        from matplotlib.figure import Figure
        import numpy as np
        app=self.app();fig=Figure()
        draw_comparison(fig,app.sim.records)
        for i,name in enumerate(('PF','KF')):
            score=app.sim.summary()[name]
            self.assertAlmostEqual(fig.axes[0].lines[i].get_ydata()[-1],score['error'])
            self.assertAlmostEqual(fig.axes[1].lines[i].get_ydata()[-1],score['accuracy'])
        draw_comparison(fig,[])
        self.assertEqual(len(fig.axes[0].lines),0)

    def test_empty_run_clears_selected_data(self):
        app=self.app();app.redraw();app.sim.records=[]
        app.refresh_tables()
        self.assertEqual(app.table.rows,{})
        self.assertEqual(app.selected_step.get(),'0')


if __name__=='__main__':unittest.main(verbosity=2)
