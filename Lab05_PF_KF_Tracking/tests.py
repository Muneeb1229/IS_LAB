import unittest
from dataclasses import replace
import numpy as np
from core import (Settings, Grid, Simulation, ParticleTracker, KalmanTracker,
                  assignment, associate_without_swaps, cardinal_segments, CSV_COLUMNS)


class Tests(unittest.TestCase):
    def test_input_limits(self):
        for kwargs in ({'agents':1},{'obstacles':24.9},{'obstacles':30.1},
                       {'sensor':0},{'motion':-1},{'size':9},{'steps':0},
                       {'particles':99},{'agents':100,'particles':100000}):
            with self.assertRaises(ValueError):Settings(**kwargs).validate()

    def test_connected_obstacles_and_cardinal_routes(self):
        for size in (10,17,32):
            for pct in (25,28,30):
                g=Grid(size,pct,np.random.default_rng(4))
                self.assertTrue(25<=g.obstacle_percent<=30)
                self.assertTrue(np.all(g.distances(g.hub)>=0))
                for start in (0,len(g.coords)-1):
                    path=g.coords[g.route(start,g.hub)]
                    np.testing.assert_array_equal(np.abs(np.diff(path,axis=0)).sum(axis=1),1)

    def test_planned_intersection(self):
        sim=Simulation(Settings(agents=12,particles=100))
        for route in sim.planned:self.assertIn(sim.grid.hub,route)

    def test_motion_no_collision_or_swaps(self):
        sim=Simulation(Settings(size=12,agents=12,motion=.5,particles=200,steps=60))
        before=sim.grid.coords[sim.starts]
        for _ in range(60):
            r=sim.step();p=r['truth']
            self.assertTrue(np.all(np.abs(p-before).sum(axis=1)<=1))
            self.assertEqual(len(np.unique(p,axis=0)),12)
            self.assertFalse(sim.grid.walls[tuple(p.T)].any())
            for a in range(12):
                for b in range(a+1,12):
                    self.assertFalse(np.array_equal(p[a],before[b]) and np.array_equal(p[b],before[a]))
            before=p

    def test_truth_independent_of_particle_count(self):
        a=Simulation(Settings(particles=100,steps=10))
        b=Simulation(Settings(particles=2000,steps=10))
        for _ in range(10):
            x,y=a.step(),b.step()
            for key in ('truth','sources','detections','commands'):
                np.testing.assert_array_equal(x[key],y[key])

    def test_commands_are_not_realized_truth(self):
        sim=Simulation(Settings(motion=.5,particles=100,steps=20))
        before=sim.grid.coords[sim.starts];different=False
        for _ in range(20):
            r=sim.step()
            different |= not np.array_equal(r['truth']-before,r['commands'])
            before=r['truth']
        self.assertTrue(different)

    def test_particle_weights_and_kalman_covariance(self):
        sim=Simulation(Settings(particles=300,sensor=.8,steps=20))
        for _ in range(20):
            r=sim.step()
            np.testing.assert_allclose(sim.pf.weights.sum(axis=1),1)
            self.assertTrue(np.isfinite(sim.pf.weights).all())
            self.assertTrue(np.all(sim.pf.particles>=0))
            self.assertTrue(np.all(sim.pf.particles<len(sim.grid.coords)))
            self.assertTrue(np.all(np.linalg.eigvalsh(sim.kf.P)>0))
            for m in r['methods'].values():
                np.testing.assert_array_equal(np.sort(m['chosen']),np.arange(sim.settings.agents))
                expected=100*np.abs(m['positions']-r['truth']).sum(axis=1)/sim.grid.diameter
                np.testing.assert_allclose(m['error'],expected)
                np.testing.assert_array_equal(m['correct'],r['sources'][m['chosen']]==np.arange(6))

    def test_association_does_not_accept_sources(self):
        import inspect
        for cls in (ParticleTracker,KalmanTracker):
            names=inspect.signature(cls.update).parameters
            self.assertNotIn('truth',names);self.assertNotIn('sources',names)

    def test_assignment_permutation(self):
        cost=np.array([[20,0,10],[10,20,0],[0,10,20]])
        np.testing.assert_array_equal(assignment(cost),[1,2,0])

    def test_no_swap_association_repair(self):
        g=Grid(10,28,np.random.default_rng(1))
        previous=np.array([[5,4],[5,5]])
        detections=previous[::-1].astype(float)
        chosen=associate_without_swaps(np.array([[0.,1.],[1.,0.]]),previous,detections,g)
        np.testing.assert_array_equal(chosen,[1,0])

    def test_empty_and_export(self):
        sim=Simulation(Settings(steps=2,particles=100))
        self.assertEqual(list(sim.rows()),[])
        sim.step();sim.step();self.assertIsNone(sim.step())
        self.assertEqual(len(list(sim.rows())),2*2*6)
        for row in sim.rows():self.assertEqual(len(row),len(CSV_COLUMNS))
        for name,s in sim.summary().items():
            hits=np.array([r['methods'][name]['hit'] for r in sim.records])
            self.assertEqual(s['accuracy'],100*hits.mean())

    def test_display_has_no_diagonal_segments(self):
        path=cardinal_segments(np.array([[0,0],[1,0],[2,1],[2,4],[2,5]]))
        for a,b in zip(path,path[1:]):
            if np.isfinite([a,b]).all():self.assertLessEqual(np.abs(b-a).sum(),1)

    def test_plot_all_modes(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from gui import draw_map
        sim=Simulation(Settings(steps=3,particles=100))
        fig=Figure(figsize=(7,5));FigureCanvasAgg(fig);ax=fig.subplots()
        draw_map(ax,sim);fig.canvas.draw()
        for _ in range(3):sim.step()
        for view in ('Both','PF','KF','Actual only'):
            draw_map(ax,sim,view);fig.canvas.draw()


if __name__=='__main__':unittest.main(verbosity=2)
