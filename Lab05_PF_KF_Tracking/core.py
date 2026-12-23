"""Lab 5: anonymous multi-target tracking. Truth never enters tracker updates."""
from dataclasses import dataclass, asdict
from collections import deque
import time
import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Settings:
    agents: int = 6
    size: int = 20
    obstacles: float = 28.0
    sensor: float = 0.20  # Gaussian standard deviation, cells per coordinate
    motion: float = 0.10  # probability of taking a random legal action
    particles: int = 2000  # per agent
    steps: int = 100
    seed: int = 7

    def validate(self):
        for key, lo, hi in [('agents', 2, 100), ('size', 10, 64),
                            ('particles', 100, 200000), ('steps', 1, 2000),
                            ('seed', 0, 2**32-1)]:
            value = getattr(self, key)
            if not isinstance(value, (int, np.integer)) or not lo <= value <= hi:
                raise ValueError(f'{key}: use an integer from {lo} to {hi}.')
        if not 25 <= self.obstacles <= 30:
            raise ValueError('Obstacle percentage must be 25–30%.')
        if not 0.01 <= self.sensor <= 3:
            raise ValueError('Sensor standard deviation must be 0.01–3 cells.')
        if not 0 <= self.motion <= 0.8:
            raise ValueError('Motion noise must be 0–0.8.')
        if self.agents*self.particles > 4000000:
            raise ValueError('Use at most 4 million particles in total.')
        if self.agents > int(self.size*self.size*(1-self.obstacles/100))//2:
            raise ValueError('Choose a larger grid for this many agents.')
        return self


class Grid:
    def __init__(self, size, percent, rng):
        self.size = size
        self.walls = np.zeros((size, size), dtype=bool)
        # Keep a shared central cross; every planned path visits its hub.
        mid = size//2
        candidates = np.array([(r,c) for r in range(size) for c in range(size)
                               if r != mid and c != mid])
        rng.shuffle(candidates)
        minimum = int(np.ceil(.25*size*size))
        maximum = int(np.floor(.30*size*size))
        target = int(np.clip(round(size*size*percent/100), minimum, maximum))
        count = 0
        for r,c in candidates:
            self.walls[r,c] = True
            if label(~self.walls)[1] != 1:
                self.walls[r,c] = False
            else:
                count += 1
            if count == target:
                break
        if count != target:
            raise RuntimeError('Could not build the requested connected map. Try another seed.')
        self.coords = np.argwhere(~self.walls)
        self.index = np.full((size,size), -1, dtype=int)
        self.index[tuple(self.coords.T)] = np.arange(len(self.coords))
        self.hub = int(self.index[mid,mid])
        self.neighbors = []
        for r,c in self.coords:
            self.neighbors.append([int(self.index[a,b]) for a,b in
                ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                if 0 <= a < size and 0 <= b < size and self.index[a,b] >= 0])
        self.moves = np.zeros((len(self.coords),5), dtype=int)
        self.degree = np.zeros(len(self.coords), dtype=int)
        for i,ns in enumerate(self.neighbors):
            options = [i]+ns
            self.moves[i,:len(options)] = options
            self.degree[i] = len(options)
        self.tree = cKDTree(self.coords)
        sums = self.coords.sum(axis=1)
        diffs = self.coords[:,0]-self.coords[:,1]
        self.diameter = int(max(np.ptp(sums), np.ptp(diffs)))
        self._distances = {}

    @property
    def obstacle_percent(self):
        return 100*float(self.walls.mean())

    def distances(self, goal):
        goal = int(goal)
        if goal not in self._distances:
            d = np.full(len(self.coords), -1, dtype=int)
            d[goal] = 0
            q = deque([goal])
            while q:
                x = q.popleft()
                for y in self.neighbors[x]:
                    if d[y] < 0:
                        d[y] = d[x]+1
                        q.append(y)
            self._distances[goal] = d
        return self._distances[goal]

    def toward(self, x, goal):
        if x == goal:
            return x
        d = self.distances(goal)
        return min(self.neighbors[x], key=lambda y:d[y])

    def route(self, start, goal):
        result = [int(start)]
        while result[-1] != goal:
            result.append(self.toward(result[-1], goal))
        return np.asarray(result)

    def snap(self, points):
        return self.coords[self.tree.query(points)[1]]


def assignment(cost):
    rows, cols = linear_sum_assignment(cost)
    chosen = np.empty(len(rows), dtype=int)
    chosen[rows] = cols
    return chosen


def associate_without_swaps(cost, previous, detections, grid):
    """Hard association with the simulator's no head-on edge swap constraint.

    Start with Hungarian assignment. For each detected reciprocal swap, compare
    the two possible single-edge exclusions and keep the cheaper assignment.
    This is a bounded greedy constraint repair, not an exact joint posterior.
    """
    cost = cost.copy()
    cells = grid.snap(detections)
    for _ in range(len(previous)*2):
        chosen = assignment(cost)
        selected = cells[chosen]
        # Vectorized pair detection keeps large-N association inexpensive.
        reaches = np.all(selected[:,None,:]==previous[None,:,:],axis=2)
        adjacent = np.abs(previous[:,None,:]-previous[None,:,:]).sum(axis=2)==1
        pairs = np.argwhere(np.triu(reaches & reaches.T & adjacent,k=1))
        if not len(pairs):return chosen
        pair = pairs[0]
        candidates=[]
        for a in pair:
            proposal=cost.copy();proposal[a,chosen[a]]=1e100
            alternative=assignment(proposal)
            candidates.append((proposal[np.arange(len(previous)),alternative].sum(),proposal))
        cost=min(candidates,key=lambda item:item[0])[1]
    return assignment(cost)


class ParticleTracker:
    """Independent bootstrap PFs coupled by one-to-one association.

    No factorial joint state: association integrates the predicted particle
    histogram against each anonymous detection's Gaussian likelihood.
    """
    def __init__(self, grid, starts, particles, sigma, rng):
        self.grid, self.sigma, self.rng = grid, sigma, rng
        self.particles = np.repeat(np.asarray(starts)[:,None], particles, axis=1)
        self.n, self.count = self.particles.shape
        self.weights = np.full(self.particles.shape, 1/particles)
        self.previous = grid.coords[starts].copy()

    def update(self, detections, commands, motion):
        g = self.grid
        # Published intended command, not the simulator's realized displacement.
        proposed = g.coords[self.particles]+commands[:,None,:]
        valid = ((proposed>=0)&(proposed<g.size)).all(axis=2)
        clipped = np.clip(proposed,0,g.size-1)
        dest = g.index[clipped[:,:,0],clipped[:,:,1]]
        dest = np.where(valid & (dest>=0),dest,self.particles)
        # Extra waiting/random mass accommodates collision avoidance.
        offsets = (self.rng.random(self.particles.shape)*g.degree[self.particles]).astype(int)
        random_moves = g.moves[self.particles, offsets]
        explore = self.rng.random(self.particles.shape) < min(.95,motion+.15)
        self.particles = np.where(explore,random_moves,dest)
        hist = np.stack([np.bincount(p, weights=w, minlength=len(g.coords))
                         for p,w in zip(self.particles,self.weights)])
        dist2 = ((g.coords[:,None,:]-detections[None,:,:])**2).sum(axis=2)
        log_likelihood = -.5*dist2/(self.sigma**2)
        # Detection-wise constant removed: invariant to complete assignment.
        density = np.exp(log_likelihood-log_likelihood.max(axis=0))
        cost = -np.log(np.maximum(hist@density, 1e-300))
        chosen = associate_without_swaps(cost,self.previous,detections,g)
        estimates = np.empty((self.n,2), dtype=int)
        ess = np.empty(self.n)
        for a,obs in enumerate(chosen):
            log_w = np.log(np.maximum(self.weights[a],1e-300))+log_likelihood[self.particles[a],obs]
            w = np.exp(log_w-log_w.max())
            w /= w.sum()
            posterior = np.bincount(self.particles[a], weights=w, minlength=len(g.coords))
            estimates[a] = g.coords[posterior.argmax()]
            ess[a] = 1/np.dot(w,w)
            if ess[a] < self.count*.5:
                cdf = np.cumsum(w); cdf[-1] = 1
                positions = (self.rng.random()+np.arange(self.count))/self.count
                self.particles[a] = self.particles[a,np.searchsorted(cdf,positions)]
                self.weights[a].fill(1/self.count)
            else:
                self.weights[a] = w
        self.previous = estimates.copy()
        return estimates, chosen, ess


class KalmanTracker:
    """Linear controlled random-walk KF: x[t]=x[t-1]+u[t]+w, z=x+v.

    The nominal command is known; realized noise and collision stops are hidden.
    Gaussian state remains continuous. Snap only for output and evaluation.
    """
    def __init__(self, grid, starts, sigma, motion):
        self.grid = grid
        self.x = grid.coords[starts].astype(float)
        self.P = np.tile(np.eye(2)*.01, (len(starts),1,1))
        self.Q = np.eye(2)*(.20+motion)
        self.R = np.eye(2)*sigma**2
        self.previous = grid.coords[starts].copy()

    def update(self, detections, commands):
        self.x = self.x+commands
        self.P = self.P+self.Q
        S = self.P+self.R
        residual = detections[None,:,:]-self.x[:,None,:]
        inv = np.linalg.inv(S)
        cost = .5*(np.einsum('ani,aij,anj->an',residual,inv,residual)+
                   np.linalg.slogdet(S)[1][:,None])
        chosen = associate_without_swaps(cost,self.previous,detections,self.grid)
        K = self.P@inv
        self.x += np.einsum('aij,aj->ai',K,detections[chosen]-self.x)
        I_K = np.eye(2)-K
        self.P = I_K@self.P@I_K.transpose(0,2,1)+K@self.R@K.transpose(0,2,1)
        self.previous = self.grid.snap(self.x)
        return self.previous.copy(), chosen, self.x.copy()


class Simulation:
    def __init__(self, settings=Settings()):
        self.settings = settings.validate()
        # Independent streams keep truth identical when particle count changes.
        seeds = np.random.SeedSequence(settings.seed).spawn(3)
        map_rng, self.rng, pf_rng = [np.random.default_rng(s) for s in seeds]
        self.grid = g = Grid(settings.size, settings.obstacles, map_rng)
        self.starts = map_rng.choice(len(g.coords),settings.agents,replace=False)
        self.state = self.starts.copy()
        self.goals = np.full(settings.agents,g.hub,dtype=int)
        self.phase = np.zeros(settings.agents,dtype=int)
        self.destinations = map_rng.choice(len(g.coords),settings.agents,replace=False)
        for a in range(settings.agents):
            if self.destinations[a] == g.hub:
                self.destinations[a] = (g.hub+1)%len(g.coords)
        self.planned = [np.concatenate((g.route(s,g.hub),g.route(g.hub,d)[1:]))
                        for s,d in zip(self.starts,self.destinations)]
        self.pf = ParticleTracker(g,self.starts,settings.particles,settings.sensor,pf_rng)
        self.kf = KalmanTracker(g,self.starts,settings.sensor,settings.motion)
        self.records = []

    def step(self):
        if len(self.records) >= self.settings.steps:
            return None
        start = time.perf_counter(); g = self.grid
        # A traffic controller broadcasts nominal cardinal commands. It knows
        # simulator positions to plan, but trackers receive only these commands.
        # Motion noise is sampled AFTER dispatch, so commands are not truth moves.
        order = np.roll(np.arange(self.settings.agents),-len(self.records)%self.settings.agents)
        commands = np.zeros((self.settings.agents,2),dtype=int)
        reserved = set(map(int,self.state))
        nominal = self.state.copy()
        for a in order:
            x = int(self.state[a])
            if x == self.goals[a]:
                self.phase[a] ^= 1
                self.goals[a] = self.destinations[a] if self.phase[a] else g.hub
            intended = g.toward(x,int(self.goals[a]))
            if intended == x or intended not in reserved:
                reserved.remove(x);reserved.add(int(intended))
                nominal[a] = intended
                commands[a] = g.coords[intended]-g.coords[x]
        occupied = set(map(int,self.state))
        for a in order:
            x = int(self.state[a]); intended = nominal[a]
            if self.rng.random() < self.settings.motion:
                intended = self.rng.choice(g.moves[x,:g.degree[x]])
            if intended == x or intended not in occupied:
                occupied.remove(x);occupied.add(int(intended))
                self.state[a] = intended
        truth = g.coords[self.state].copy()
        sources = self.rng.permutation(self.settings.agents)
        detections = truth[sources]+self.rng.normal(0,self.settings.sensor,truth.shape)
        pf_start = time.perf_counter()
        pf, pa, ess = self.pf.update(detections,commands,self.settings.motion)
        pf_ms = (time.perf_counter()-pf_start)*1000
        kf_start = time.perf_counter()
        kf, ka, raw = self.kf.update(detections,commands)
        kf_ms = (time.perf_counter()-kf_start)*1000
        record = dict(t=len(self.records)+1,truth=truth,detections=detections,
                      sources=sources,commands=commands,methods={},ms=(time.perf_counter()-start)*1000)
        for name,positions,chosen,ms in [('PF',pf,pa,pf_ms),('KF',kf,ka,kf_ms)]:
            record['methods'][name] = dict(positions=positions,chosen=chosen,
                correct=sources[chosen]==np.arange(self.settings.agents),
                hit=np.all(positions==truth,axis=1),
                error=100*np.abs(positions-truth).sum(axis=1)/g.diameter,ms=ms)
        record['ess'] = ess; record['kf_raw'] = raw
        self.records.append(record)
        return record

    def summary(self):
        result = {}
        for name in ('PF','KF'):
            methods = [r['methods'][name] for r in self.records]
            if not methods:
                result[name] = dict(accuracy=0.,association=0.,error=0.,ms=0.)
            else:
                result[name] = dict(accuracy=100*np.mean([m['hit'] for m in methods]),
                    association=100*np.mean([m['correct'] for m in methods]),
                    error=np.mean([m['error'] for m in methods]),
                    ms=np.mean([m['ms'] for m in methods]))
        return result

    def rows(self):
        for r in self.records:
            for a in range(self.settings.agents):
                for name,m in r['methods'].items():
                    yield [r['t'],a+1,name,*r['truth'][a],*m['positions'][a],
                           round(float(m['error'][a]),4),bool(m['hit'][a]),
                           int(m['chosen'][a])+1,int(r['sources'][m['chosen'][a]])+1,
                           bool(m['correct'][a]),*r['commands'][a],
                           *r['detections'][m['chosen'][a]]]


CSV_COLUMNS = ['step','agent','method','actual row','actual col','estimated row',
               'estimated col','error (%)','exact cell correct','assigned reading',
               'reading true source','association correct','command row','command col',
               'assigned measurement row','assigned measurement col']


def cardinal_segments(points):
    """Do not draw an impossible diagonal/jump between marginal estimates."""
    result = []
    for i,p in enumerate(points):
        if i and np.abs(p-points[i-1]).sum() > 1:
            result.append([np.nan,np.nan])
        result.append(p)
    return np.asarray(result)
