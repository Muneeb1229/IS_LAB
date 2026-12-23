import unittest
import numpy as np
from model import *
class Tests(unittest.TestCase):
    def test_reference(self):
        m=models()
        self.assertEqual(len(m),4)
        self.assertEqual(m[0][0][3,7],.9810000000000001)
        self.assertEqual(m[1][1][3],.12)
        self.assertEqual(m[2][1][11],.06)
        self.assertEqual(m[3][1][5],.10)
        np.testing.assert_allclose(TRANSITION.sum(axis=1),1)
        self.assertEqual(len(SCHEDULE),160)
    def test_scaling(self):
        for k in [1,10,100]:
            for a,b in zip(models(),models(k)):
                np.testing.assert_allclose(b[2],a[2]*k*k)
                np.testing.assert_array_equal(a[4],b[4])
    def test_sensors(self):
        s=default_sensors();s['T']['std'][0]=2
        s['F']['H'][0]=np.eye(12)[3].tolist()
        bank=models(sensors=s)
        self.assertEqual(bank[2][4][0,0],4)
        self.assertEqual(bank[1][3][0,3],1)
        self.assertEqual(bank[0][4][0,0],.25)
    def test_runs(self):
        for k in [1,10,100]:
            e=Experiment(k).finish()
            self.assertEqual(len(e.records),160)
            for r in e.records:
                self.assertAlmostEqual(r['prob'].sum(),1)
                self.assertTrue(np.isfinite(r['SKF']).all())
            self.assertGreater(np.linalg.eigvalsh(e.skf.covariance).min(),0)
            m=e.metrics()
            truth=np.array([r['truth'] for r in e.records])
            for n in ['KF','SKF']:
                expected=np.sqrt(np.mean((np.array([r[n] for r in e.records])-truth)**2,axis=0))
                np.testing.assert_allclose(m[n],expected)
    def test_reproducibility(self):
        a=Experiment().finish();b=Experiment().finish()
        np.testing.assert_array_equal([r['SKF'] for r in a.records],[r['SKF'] for r in b.records])
    def test_filter_inputs(self):
        import inspect
        self.assertEqual(list(inspect.signature(SwitchingKF.step).parameters),['self','z'])
    def test_identical_models_reduce_to_kf(self):
        bank=[models()[0]]*4;imm=SwitchingKF(bank);kf=OrdinaryKF(bank[0])
        for i in range(20):
            z=np.array([.1*i,0,2,0])
            np.testing.assert_allclose(imm.step(z)[0],kf.step(z),atol=1e-10)
    def test_plotting(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from plots import graphs
        e=Experiment()
        for _ in range(5):e.step()
        for kind in ['Position','Velocity','Attitude','Rates','Modes','RMSE']:
            fig=Figure(figsize=(10,7));FigureCanvasAgg(fig)
            graphs(fig,e,kind);fig.canvas.draw()
if __name__=='__main__':unittest.main(verbosity=2)
