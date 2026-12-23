"""Run: python -m unittest -v tests. No desktop required."""
import unittest
import time
import numpy as np
from model import *
from inference import *
from experiments import analyse
from config import SCENARIOS

class ModelTests(unittest.TestCase):
    def setUp(self):self.m=validate_maze(Maze())
    def test_random_case_constraints_and_new_selection(self):
        rng=np.random.default_rng(7)
        for case in ('Close','Overlapping','Non-overlapping'):
            previous=None;seen=set()
            for _ in range(20):
                cells=random_case(self.m,case,rng,previous)
                self.assertNotEqual(cells,previous);previous=cells;seen.add(tuple(cells))
                sa,ga,sb,gb=[self.m.index[c] for c in cells]
                a=shortest_path(self.m,sa,ga);b=shortest_path(self.m,sb,gb)
                self.assertGreaterEqual(len(a),3);self.assertGreaterEqual(len(b),3)
                self.assertNotEqual(sa,sb);self.assertNotEqual(ga,gb)
                if case=='Close':
                    self.assertLessEqual(len(shortest_path(self.m,sa,sb)),3)
                    self.assertLessEqual(len(shortest_path(self.m,ga,gb)),3)
                elif case=='Overlapping':self.assertGreaterEqual(len(set(a)&set(b)),2)
                else:self.assertTrue(set(a).isdisjoint(b))
            self.assertGreater(len(seen),1)
    def test_percentage_and_cardinal_display(self):
        maze=Maze(('...','...'))
        self.assertAlmostEqual(error_percentage_scale(maze),100/3)
        truth=np.array([[[0,0],[0,0]]])
        estimate=np.array([[[1,2],[0,1]]])
        result=metrics(estimate,np.array([0]),truth,np.array([0]),0,error_percentage_scale(maze))
        np.testing.assert_allclose(result['error'],[[100,100/3]])
        points=np.array([[0,0],[0,1],[1,2],[1,0],[0,0]])
        drawn=cardinal_plot_path(points)
        for a,b in zip(drawn,drawn[1:]):
            if np.isfinite([a,b]).all():
                self.assertLessEqual(np.abs(b-a).sum(),1)
                self.assertLessEqual(np.count_nonzero(b-a),1)
        np.testing.assert_array_equal(drawn[np.isfinite(drawn).all(axis=1)],points)

    def test_uniform_prior(self):
        n=self.m.n;F=prior(n)
        self.assertEqual(n,42)
        self.assertTrue(np.all(F==1/(2*n*n)))
        a,b,w=marginals(F)
        np.testing.assert_allclose(a,1/n);np.testing.assert_allclose(b,1/n)
        np.testing.assert_allclose(w,[.5,.5]);self.assertGreater(F[:,0,0].sum(),0)
    def test_transition_sensor(self):
        for eps in (.01,.1,.3):
            T=system_transition(self.m,eps)
            np.testing.assert_allclose(T.sum(axis=1),1)
            np.testing.assert_allclose(build_sensor_vectors(self.m,eps).sum(axis=0),1)
        np.testing.assert_allclose(system_transition(self.m,.01),system_transition(self.m,.3))
    def test_motion_frequencies(self):
        # The restored corridor map has no four-way junction; use a tiny
        # open fixture to test all three alternatives of the noisy command.
        self.m=Maze(('...','...','...'))
        x=next(i for i,ns in enumerate(self.m.neighbors) if len(ns)==4)
        y=self.m.neighbors[x][0];c=self.m.coords[y]-self.m.coords[x];p=motion_row(self.m,x,c,.24)
        rng=np.random.default_rng(5);sample=rng.choice(self.m.n,100000,p=p)
        freq=np.bincount(sample,minlength=self.m.n)/len(sample)
        self.assertAlmostEqual(freq[y],.76,delta=.008)
        for z in self.m.neighbors[x][1:]:self.assertAlmostEqual(freq[z],.08,delta=.005)
        self.assertTrue(np.all(np.abs(self.m.coords[sample]-self.m.coords[x]).sum(axis=1)==1))
        dead=Maze(('...',));np.testing.assert_allclose(motion_row(dead,0,np.array([0,1]),.3),[0,1,0])
    def test_generator(self):
        r=generate_run(self.m,[0,10],[20,30],steps=4000,seed=20)
        for rec in r:self.assertEqual(set(rec['sources']),{'A','B'});self.assertEqual(len(rec['obs']),2)
        # Independent association draws tested with goals that cannot both finish
        # quickly: directly collect many short independent seeds.
        ws=[generate_run(self.m,[0,10],[20,30],steps=1,seed=i)[0]['w'] for i in range(3000)]
        self.assertAlmostEqual(np.mean(ws),.5,delta=.04)
        for prev,nxt in zip(r,r[1:]):
            dist=np.abs(self.m.coords[list(prev['state'])]-self.m.coords[list(nxt['state'])]).sum(axis=1)
            self.assertTrue(np.all(dist<=1))
    def test_filter_smoothing_symmetry(self):
        m=self.m;O=build_sensor_vectors(m,.01);T=system_transition(m,.1)
        F=prior(m.n);fs=[];ls=[];ts=[]
        for obs in [(6,9),(1,7),(15,0),(2,2)]:
            L=likelihood(O,obs);F=forward_filter_step(F,L,(T,T) if fs else None)
            self.assertAlmostEqual(F.sum(),1);self.assertTrue(np.isfinite(F).all())
            np.testing.assert_allclose(F,F[::-1].transpose(0,2,1),atol=1e-14)
            fs.append(F);ls.append(L);ts.append((T,T))
        s=smooth_full(fs,ls,ts)
        np.testing.assert_allclose(s[-1],fs[-1]);np.testing.assert_allclose(s,smooth(fs,ls,ts))
        np.testing.assert_allclose([f.sum() for f in s],1)
        np.testing.assert_allclose(smooth(fs,ls,ts,lag=0),fs)
    def test_brute_force_inference(self):
        # Dense oracle ONLY for tiny test model. Production never builds it.
        m=Maze(('...','...'));n=m.n;rng=np.random.default_rng(10)
        A=rng.random((n,n));A/=A.sum(axis=1,keepdims=True)
        B=rng.random((n,n));B/=B.sum(axis=1,keepdims=True)
        h=np.array([[.8,.2],[.3,.7]])
        states=list(np.ndindex(2,n,n));K=np.array([[h[w,v]*A[a,c]*B[b,d] for v,c,d in states] for w,a,b in states])
        O=build_sensor_vectors(m,.13);ls=[likelihood(O,o) for o in [(6,9),(7,0),(2,11)]];ts=[(A,B)]*3
        F=prior(n);dense=F.ravel();fs=[]
        scores=log(dense)+log(ls[0].ravel());ptr=[]
        for t,L in enumerate(ls):
            F=forward_filter_step(F,L,(A,B) if t else None,h)
            dense=normalise((dense@K if t else dense)*L.ravel())
            np.testing.assert_allclose(F.ravel(),dense,atol=1e-13);fs.append(F)
            if t:
                c=scores[:,None]+log(K);ptr.append(c.argmax(axis=0));scores=c.max(axis=0)+log(L.ravel())
        node=int(scores.argmax());path=[states[node]]
        for p in ptr[::-1]:node=int(p[node]);path.append(states[node])
        np.testing.assert_array_equal(viterbi_prefix(ls,ts,h),path[::-1])
        np.testing.assert_array_equal(viterbi_prefix(ls[:1],ts[:1])[0],np.unravel_index((prior(n)*ls[0]).argmax(),(2,n,n)))
        beta=np.ones(2*n*n);dense_s=[]
        for t in range(2,-1,-1):
            dense_s.append(normalise(fs[t].ravel()*beta))
            if t:beta=normalise(K@(ls[t].ravel()*beta))
        np.testing.assert_allclose(np.array(smooth_full(fs,ls,ts,h)).reshape(3,-1),dense_s[::-1],atol=1e-13)
    def test_prefix_physical_paths_and_runtime(self):
        m=self.m;loc=SCENARIOS['Overlapping'];ids=[m.index[x] for x in loc]
        records=generate_run(m,[ids[0],ids[2]],[ids[1],ids[3]],42,seed=4)
        start=time.perf_counter()
        for t in range(1,len(records)+1):
            d=analyse(m,records[:t],eps_s=.01)
            np.testing.assert_array_equal(d['methods']['Viterbi']['jumps'],[0,0])
            np.testing.assert_allclose(d['methods']['Filter']['prob'],.5,atol=1e-12)
        elapsed=time.perf_counter()-start
        print(f'\n{len(records)} prefixes, {m.n} free cells: {elapsed:.3f}s total, {elapsed/len(records):.3f}s/prefix')
        self.assertLess(elapsed/len(records),2)
    def test_debug_and_alignment(self):
        m=self.m;records=generate_run(m,[0,10],[20,30],10,seed=12)
        d=analyse(m,records,known=True)
        self.assertTrue(np.isfinite(d['filters']).all())
        np.testing.assert_array_equal(d['methods']['Viterbi']['jumps'],[0,0])
        truth=np.array([[[0,0],[1,1]],[[0,1],[1,2]]])
        self.assertEqual(alignment(truth[:,::-1],truth),1)

if __name__=='__main__':unittest.main(verbosity=2)
