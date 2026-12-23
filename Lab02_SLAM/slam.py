"""
LAB-2 : Grid SLAM (Localization + Map Update) with interactive GUI  -- LARGE UI VERSION
======================================================================
Run:  python slam_lab2_large.py            (auto-scales to your screen)
      python slam_lab2_large.py 1.6        (force a scale factor, e.g. 1.6)

Only the GUI sizes were changed (cells, fonts, canvases, sliders, buttons).
The SLAM logic (world generation, localization, map update, motion model,
auto-explore) is exactly the same as the original.

Whiteboard ke mutabiq GUI ke parts:
  [Actual Complete Map]   vs  [Estimated Complete Map]   (10 x 10)
  [Perception]            vs  [Estimate of Perception Maps x15]
  [Matching Table]  rows = Stay/Up/Down/Left/Right
                    cols = 0 deg / 15 deg CW / 15 deg CCW   (5 x 3 = 15)
  [Estimated Pose]  and  [Error in Pose slider]
  Seed box -> random obstacles (25% se 30%), same seed = same world.
"""
import math
import random
import sys
import zlib
import tkinter as tk
from collections import deque
from tkinter import messagebox

# ------------------------------ PARAMETERS ------------------------------
N = 10                                   # 10 x 10 grid
FOV = 3                                  # 3 x 3 field of view
HALF = FOV // 2
OFF = range(-HALF, HALF + 1)
OBST_LO = math.ceil(0.25 * N * N)        # 25 %
OBST_HI = math.floor(0.30 * N * N)       # 30 %
MOVES = {"Stay": (0, 0), "Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
ROTS = {"0°": 0, "15° CW": 15, "15° CCW": -15}
HYPS = [(m, rn) for m in MOVES for rn in ROTS]      # 15 hypotheses (5 moves x 3 rotations)
MISMATCH_W = 3.0        # perception mismatch ka penalty weight
LOST_FRAC = 0.5         # best hypothesis ke known cells mein match < 50% => "lost"
L_CLAMP = 6.0

# ------------------------------ UI SCALE ------------------------------
SCALE = 1.0
CELL, PAD = 24, 4


def sc(x):
    """Scale a pixel size."""
    return int(round(x * SCALE))


def fs(x):
    """Font size: pts -> NEGATIVE pixels, so fonts scale exactly with SCALE (Windows DPI-proof)."""
    return -max(8, int(round(x * 4 / 3 * SCALE)))


def set_scale(s):
    global SCALE, CELL, PAD
    SCALE = s
    CELL, PAD = sc(24), sc(4)


def inside(r, c):
    return 0 <= r < N and 0 <= c < N


def body_to_world(r, c, th, i, j):
    """Robot-frame offset (i=row, j=col; forward = up) -> world cell, heading th deg CW."""
    t = math.radians(th)
    s, co = math.sin(t), math.cos(t)
    return (int(math.floor(r + j * s + i * co + 0.5)),
            int(math.floor(c + j * co - i * s + 0.5)))


# ------------------------------ WORLD ------------------------------
def connected(grid):
    free = [(r, c) for r in range(N) for c in range(N) if grid[r][c] == 0]
    seen, q = {free[0]}, deque([free[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in list(MOVES.values())[1:]:
            n = (r + dr, c + dc)
            if inside(*n) and grid[n[0]][n[1]] == 0 and n not in seen:
                seen.add(n)
                q.append(n)
    return len(seen) == len(free)


def generate_world(seed):
    """Seed se reproducible world: 25-30% obstacles, free cells connected."""
    rng = random.Random(seed)
    while True:
        k = rng.randint(OBST_LO, OBST_HI)
        grid = [[0] * N for _ in range(N)]
        for idx in rng.sample(range(N * N), k):
            grid[idx // N][idx % N] = 1
        if connected(grid):
            free = [(r, c) for r in range(N) for c in range(N) if grid[r][c] == 0]
            return grid, rng.choice(free), k


# ------------------------------ SLAM ENGINE ------------------------------
class SlamEngine:
    def __init__(self, pose, sensor_err):
        self.L = [[0.0] * N for _ in range(N)]      # log-odds, 0 = unknown
        self.pose = pose                            # estimated (row, col, theta)
        self.err = sensor_err
        self.slip = 0.10                            # assumed pose-error probability (motion model)

    def p_occ(self, r, c):
        if not inside(r, c):
            return 1.0                              # boundary = wall
        return 1.0 / (1.0 + math.exp(-self.L[r][c]))

    def p_read(self, p, z):
        e = self.err
        p1 = p * (1 - e) + (1 - p) * e
        return p1 if z == 1 else 1 - p1

    def est_patch(self, r, c, th):
        """Estimated map se 3x3 perception (robot frame). None = unknown cell."""
        patch = {}
        for i in OFF:
            for j in OFF:
                wr, wc = body_to_world(r, c, th, i, j)
                unknown = inside(wr, wc) and self.L[wr][wc] == 0.0
                patch[(i, j)] = None if unknown else self.p_occ(wr, wc)
        return patch

    def evidence(self, obs, patch):
        """Actual vs estimated perception: (mismatch penalty, #known, #matched).
        Unknown cells koi evidence nahi dete; mismatch ka weight cell ki certainty par."""
        pen, nk, nm = 0.0, 0, 0
        for key, z in obs.items():
            p = patch[key]
            if p is None:
                continue
            nk += 1
            if (p > 0.5) != (z == 1):
                pen += abs(2 * p - 1)
            else:
                nm += 1
        return pen, nk, nm

    def log_prior(self, key, cmd):
        """Motion model: move aur rotation dono ki alag alag random error probability p."""
        p = min(max(self.slip, 0.02), 0.6)
        lm = math.log(1 - p) if key[0] == cmd[0] else math.log(p / (len(MOVES) - 1))
        lr = math.log(1 - p) if key[1] == cmd[1] else math.log(p / (len(ROTS) - 1))
        return lm + lr

    def localize(self, obs, cmd):
        """15 hypotheses (5 moves x 3 rotations) -> matching table -> best pose.
        score = motion prior  -  W * (perception mismatch)."""
        r, c, th = self.pose
        cand = []
        for m, (dr, dc) in MOVES.items():
            for rn, k in ROTS.items():
                cr, cc, ct = r + dr, c + dc, (th + k) % 360
                if not inside(cr, cc) or self.p_occ(cr, cc) > 0.7:
                    cand.append(((m, rn), None))     # impossible hypothesis
                    continue
                patch = self.est_patch(cr, cc, ct)
                pen, nk, nm = self.evidence(obs, patch)
                score = -MISMATCH_W * pen + self.log_prior((m, rn), cmd)
                cand.append(((m, rn), (score, patch, nk, nm, (cr, cc, ct))))
        valid = [v for _, v in cand if v]
        if not valid:
            return {k: None for k, _ in cand}, None, 0.0
        mx = max(v[0] for v in valid)
        tot = sum(math.exp(v[0] - mx) for v in valid)
        table, best = {}, None
        for key, v in cand:
            if v is None:
                table[key] = None
                continue
            table[key] = (math.exp(v[0] - mx) / tot, v[1])     # (probability, patch)
            if best is None or v[0] > best[0]:
                best = (v[0], key, v[4], v[2], v[3])
        self.pose = best[2]
        frac = 1.0 if best[3] < 3 else best[4] / best[3]        # matched / known cells
        return table, best[1], frac

    def update_map(self, obs, frac):
        if frac < LOST_FRAC:
            return False                            # lost: map corrupt na ho
        r, c, th = self.pose
        step = math.log((1 - self.err) / self.err)
        self._bump(r, c, -step)
        for (i, j), z in obs.items():
            wr, wc = body_to_world(r, c, th, i, j)
            if inside(wr, wc):
                self._bump(wr, wc, step if z == 1 else -step)
        return True

    def _bump(self, r, c, d):
        self.L[r][c] = max(-L_CLAMP, min(L_CLAMP, self.L[r][c] + d))


# ------------------------------ GUI ------------------------------
class App:
    def __init__(self, root, parent=None):
        self.root = root
        self.parent = parent or root
        # size-dependent values (computed after the scale is known)
        self.SZ = N * CELL + 2 * PAD
        self.TC, self.THW, self.THH = sc(7), sc(34), sc(31)   # thumbnail cell / width / height

        root.title("LAB-2  SLAM: Localization + Map Update")
        self.seed_var = tk.StringVar(value="42")
        self.slip = tk.DoubleVar(value=0.10)
        self.noise = tk.DoubleVar(value=0.03)
        self.rot_var = tk.StringVar(value="0°")
        self.show_truth = tk.BooleanVar(value=True)
        self.show_range = tk.BooleanVar(value=True)      # draw correction window on estimated map
        self.off_r, self.off_c, self.off_t = tk.IntVar(value=2), tk.IntVar(value=0), tk.IntVar(value=0)
        self.auto, self.steps, self.last = False, 0, None
        self._build()
        root.bind("<Key>", self.on_key)
        self.generate()

    # ---------- layout ----------
    def _build(self):
        hdr = ("Arial", fs(9), "bold")
        small = ("Arial", fs(8), "bold")
        left = tk.Frame(self.parent)
        left.grid(row=0, column=0, padx=sc(6), pady=sc(2))
        tk.Label(left, text="ACTUAL COMPLETE MAP", font=hdr).grid(row=0, column=0)
        tk.Label(left, text="ESTIMATED COMPLETE MAP", font=hdr).grid(row=0, column=1)
        self.c_act = tk.Canvas(left, width=self.SZ, height=self.SZ, bg="white", highlightthickness=1)
        self.c_est = tk.Canvas(left, width=self.SZ, height=self.SZ, bg="white", highlightthickness=1)
        self.c_act.grid(row=1, column=0, padx=sc(4))
        self.c_est.grid(row=1, column=1, padx=sc(4))
        tk.Label(left, text="PERCEPTION (3x3, robot frame)", font=hdr).grid(row=2, column=0, pady=(sc(4), 0))
        tk.Label(left, text="ESTIMATE OF PERCEPTION MAPS  x15", font=hdr).grid(row=2, column=1, pady=(sc(4), 0))
        self.c_per = tk.Canvas(left, width=self.SZ, height=sc(176), bg="white", highlightthickness=1)
        self.c_thm = tk.Canvas(left, width=self.SZ, height=sc(176), bg="white", highlightthickness=1)
        self.c_per.grid(row=3, column=0, padx=sc(4))
        self.c_thm.grid(row=3, column=1, padx=sc(4))

        right = tk.Frame(self.parent)
        right.grid(row=0, column=1, padx=sc(6), pady=sc(2), sticky="n")
        tk.Label(right, text="MATCHING TABLE  (probability of each hypothesis)", font=hdr).pack()
        tab = tk.Frame(right, bd=1, relief="solid")
        tab.pack(pady=sc(1))
        tk.Label(tab, text="", width=6).grid(row=0, column=0)
        for ci, rn in enumerate(ROTS):
            tk.Label(tab, text=rn, width=8, font=small).grid(row=0, column=ci + 1)
        self.cells = {}
        for ri, m in enumerate(MOVES):
            tk.Label(tab, text=m, width=6, font=small).grid(row=ri + 1, column=0)
            for ci, rn in enumerate(ROTS):
                lb = tk.Label(tab, text="-", width=8, relief="groove", bg="white",
                              font=("Arial", fs(8)))
                lb.grid(row=ri + 1, column=ci + 1, padx=sc(1), pady=sc(1))
                self.cells[(m, rn)] = lb
        tk.Label(right, text="green = best match (estimated pose) | blue text = commanded\norange dashed robot = pose WITHOUT correction (trusting command)\ncyan dashed cells = correction window (+-1 cell, +-15 deg)",
                 fg="#444", font=("Arial", fs(7))).pack()

        tk.Label(right, text="ESTIMATED POSE", font=hdr).pack(pady=(sc(4), 0))
        self.pose_lbl = tk.Label(right, text="", font=("Consolas", fs(10), "bold"), relief="solid",
                                 bd=1, width=34)
        self.pose_lbl.pack()

        tk.Label(right, text="ERROR IN POSE  (estimated vs actual)", font=hdr).pack(pady=(sc(6), 0))
        self.pos_lbl = tk.Label(right, text="", font=("Consolas", fs(9), "bold"), fg="#b00000")
        self.pos_lbl.pack()
        self.head_lbl = tk.Label(right, text="", font=("Consolas", fs(9), "bold"), fg="#b00000")
        self.head_lbl.pack()
        self.c_err = tk.Canvas(right, width=sc(310), height=sc(62), highlightthickness=0)
        self.c_err.pack()

        self.log = tk.Text(right, height=7, width=60, state="disabled", bg="#f6f6f6", wrap="word",
                           font=("Consolas", fs(8)))
        self.log.pack(pady=(sc(4), 0))

        rf = tk.LabelFrame(right, text="CORRECTION RANGE TEST  (inject error into ESTIMATED pose)", font=small)
        rf.pack(fill="x", pady=(sc(4), 0))
        row = tk.Frame(rf)
        row.pack(pady=sc(2))
        tk.Label(row, text="Drow").pack(side="left")
        tk.Spinbox(row, from_=-5, to=5, width=3, textvariable=self.off_r).pack(side="left", padx=sc(3))
        tk.Label(row, text="Dcol").pack(side="left")
        tk.Spinbox(row, from_=-5, to=5, width=3, textvariable=self.off_c).pack(side="left", padx=sc(3))
        tk.Label(row, text="Dtheta").pack(side="left")
        tk.Spinbox(row, from_=-90, to=90, increment=15, width=4, textvariable=self.off_t).pack(side="left", padx=sc(3))
        tk.Button(row, text="Inject", command=self.inject_custom).pack(side="left", padx=sc(4))
        pre = tk.Frame(rf)
        pre.pack(pady=sc(2))
        for txt, off, col in (("IN: 1 cell", (1, 0, 0), "#1a7f1a"), ("IN: 15 deg", (0, 0, 15), "#1a7f1a"),
                              ("OUT: 2 cells", (2, 0, 0), "#b00000"), ("OUT: diagonal", (1, 1, 0), "#b00000"),
                              ("OUT: 30 deg", (0, 0, 30), "#b00000")):
            tk.Button(pre, text=txt, fg=col, font=("Arial", fs(8), "bold"),
                      command=lambda o=off: self.inject(*o, flexible=True)).pack(side="left", padx=sc(1))
        self.range_lbl = tk.Label(rf, text="", font=("Consolas", fs(9), "bold"), justify="left")
        self.range_lbl.pack(anchor="w", padx=sc(4))
        self.stat_lbl = tk.Label(rf, text="", font=("Consolas", fs(8), "bold"), justify="left")
        self.stat_lbl.pack(anchor="w", padx=sc(4))
        tk.Label(rf, text="Tip: Pose error probability = 0 -> Inject -> press Stay a few times and watch the error",
                 fg="#444", font=("Arial", fs(7))).pack()
        tk.Checkbutton(rf, text="Show correction window on estimated map", variable=self.show_range,
                       command=self.refresh).pack(anchor="w")

        ctl = tk.LabelFrame(self.parent, text="Controls")
        ctl.grid(row=1, column=0, columnspan=2, sticky="ew", padx=sc(6), pady=sc(2))
        f1 = tk.Frame(ctl)
        f1.pack(side="left", padx=sc(8))
        r0 = tk.Frame(f1)
        r0.pack()
        tk.Label(r0, text="Seed:").pack(side="left")
        tk.Entry(r0, textvariable=self.seed_var, width=7).pack(side="left", padx=sc(2))
        tk.Button(r0, text="Generate Map", command=self.generate).pack(side="left", padx=sc(2))
        r1 = tk.Frame(f1)
        r1.pack(pady=sc(2))
        tk.Button(r1, text="Random Seed", command=self.random_seed).pack(side="left", padx=sc(2))
        tk.Button(r1, text="Reset SLAM", command=self.reset_slam).pack(side="left", padx=sc(2))
        tk.Button(r1, text="Help", command=self.help).pack(side="left", padx=sc(2))
        tk.Checkbutton(f1, text="Show ground truth", variable=self.show_truth,
                       command=self.refresh).pack()

        f2 = tk.Frame(ctl)
        f2.pack(side="left", padx=sc(8))
        tk.Button(f2, text="▲", width=4, command=lambda: self.step("Up")).grid(row=0, column=1)
        tk.Button(f2, text="◄", width=4, command=lambda: self.step("Left")).grid(row=1, column=0)
        tk.Button(f2, text="Stay", width=4, command=lambda: self.step("Stay")).grid(row=1, column=1)
        tk.Button(f2, text="►", width=4, command=lambda: self.step("Right")).grid(row=1, column=2)
        tk.Button(f2, text="▼", width=4, command=lambda: self.step("Down")).grid(row=2, column=1)

        f3 = tk.Frame(ctl)
        f3.pack(side="left", padx=sc(6))
        tk.Label(f3, text="Rotate with move:", font=small).pack(anchor="w")
        for rn in ROTS:
            tk.Radiobutton(f3, text=rn, value=rn, variable=self.rot_var).pack(anchor="w")

        tk.Scale(ctl, from_=0, to=0.6, resolution=0.05, orient="horizontal", length=sc(170),
                 label="Pose error probability", variable=self.slip,
                 width=sc(14), sliderlength=sc(30)).pack(side="left", padx=sc(6))
        tk.Scale(ctl, from_=0.02, to=0.20, resolution=0.01, orient="horizontal", length=sc(140),
                 label="Sensor noise", variable=self.noise,
                 width=sc(14), sliderlength=sc(30)).pack(side="left", padx=sc(6))

        f6 = tk.Frame(ctl)
        f6.pack(side="left", padx=sc(8))
        self.auto_btn = tk.Button(f6, text="Auto Explore: OFF", width=16, command=self.toggle_auto)
        self.auto_btn.pack(pady=sc(2))

        self.status = tk.Label(self.parent, font=("Consolas", fs(9)), justify="left", anchor="w")
        self.status.grid(row=2, column=0, columnspan=2, sticky="w", padx=sc(8))

    def help(self):
        messagebox.showinfo("Instructions", (
            "1. Seed likho -> 'Generate Map' (25-30% obstacles, same seed = same map).\n"
            "2. Arrow keys / WASD / buttons se move karo. 'Rotate with move' (ya keys 1,2,3)\n"
            "   se 0 / 15 CW / 15 CCW select karo. Space ya Stay = jagah par rukna.\n"
            "3. Left-top: actual map (robot ko nahi pata) vs robot ka estimated map.\n"
            "4. Left-bottom: current perception (3x3) aur 15 estimated perceptions.\n"
            "5. Matching table: har hypothesis ka match %. Green = best = estimated pose.\n"
            "6. 'Random pose error probability': is chance se robot COMMAND ki jagah koi aur\n"
            "   random action (15 mein se) kar deta hai. Estimated pose alag ho jata hai ->\n"
            "   Position error (cells) aur Heading error (deg) dikhte hain. Known features\n"
            "   milne par matching table galti theek kar deta hai (localization).\n"
            "7. Auto Explore: robot khud unknown area explore karta hai."))

    def logmsg(self, m):
        self.log.config(state="normal")
        self.log.insert("end", m + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    # ---------- setup ----------
    def random_seed(self):
        self.seed_var.set(str(random.randint(0, 99999)))
        self.generate()

    def generate(self):
        txt = self.seed_var.get().strip()
        try:
            self.seed = int(txt)
        except ValueError:
            self.seed = zlib.crc32(txt.encode())
        self.world, start, self.k = generate_world(self.seed)
        self.start = (start[0], start[1], 0)
        self.logmsg(f"--- Seed {self.seed}: {self.k} obstacles ({self.k}% of {N*N} cells) ---")
        self.reset_slam()

    def reset_slam(self):
        self.auto = False
        self.auto_btn.config(text="Auto Explore: OFF")
        self.rng = random.Random(self.seed + 1)            # noise/slip rng (reproducible)
        self.true = self.start
        self.eng = SlamEngine(self.start, self.noise.get())
        self.steps, self.last, self.hist = 0, None, []
        self.n_err = self.n_fix = 0          # proof counters: random errors injected / corrected
        self.rng_stat = {"in": [0, 0], "out": [0, 0]}   # [recovered, attempts] for steps that started with a wrong pose
        obs = self.sense()
        self.eng.update_map(obs, 1.0)                      # initial scan (start pose known)
        self.last = {"table": {}, "best": None, "cmd": None, "obs": obs, "score": 1.0}
        self.logmsg(f"SLAM reset. Start pose known = row {self.start[0]}, col {self.start[1]}, 0°")
        self.refresh()

    # ---------- simulated robot ----------
    def sense(self):
        r, c, th = self.true
        obs = {}
        for i in OFF:
            for j in OFF:
                if i == 0 and j == 0:
                    continue
                wr, wc = body_to_world(r, c, th, i, j)
                z = 1 if not inside(wr, wc) else self.world[wr][wc]
                if self.rng.random() < self.noise.get():
                    z = 1 - z
                obs[(i, j)] = z
        return obs

    def step(self, move, rot=None):
        rot = rot or self.rot_var.get()
        r, c, th = self.true
        cmd = (move, rot)
        p = self.slip.get()                                     # RANDOM POSE ERROR
        em, er = move, rot
        if self.rng.random() < p:                               # translation error
            em = self.rng.choice([m for m in MOVES if m != move])
        if self.rng.random() < p:                               # rotation error
            er = self.rng.choice([k for k in ROTS if k != rot])
        exe = (em, er)
        dr, dc = MOVES[exe[0]]
        nr, nc = r + dr, c + dc
        out = "as commanded" if exe == cmd else f"RANDOM ERROR -> executed {exe[0]}+{exe[1]}"
        if exe[0] != "Stay" and (not inside(nr, nc) or self.world[nr][nc] == 1):
            nr, nc = r, c
            out += " (BLOCKED, stayed)"
        self.true = (nr, nc, (th + ROTS[exe[1]]) % 360)
        self.steps += 1

        obs = self.sense()
        self.eng.err = self.noise.get()
        self.eng.slip = self.slip.get()
        prev = self.eng.pose                                    # estimated pose BEFORE this step
        table, best, score = self.eng.localize(obs, (move, rot))
        ok = self.eng.update_map(obs, score)
        # --- PROOF (display only): pose if we had blindly trusted the command (no correction) ---
        dr_pose = (prev[0] + MOVES[move][0], prev[1] + MOVES[move][1], (prev[2] + ROTS[rot]) % 360)
        self.last = {"table": table, "best": best, "cmd": (move, rot), "obs": obs, "score": score,
                     "dr": dr_pose}
        d = self.pose_error()
        self.hist.append((d[0], abs(d[3])))
        t = self.true
        dr_pos = math.hypot(dr_pose[0] - t[0], dr_pose[1] - t[1])
        dr_hd = abs((dr_pose[2] - t[2] + 180) % 360 - 180)
        tag = ""
        if exe != cmd:                                          # a random pose error really happened
            self.n_err += 1
            if best == exe:
                self.n_fix += 1
                tag = " | POSE CORRECTED (matching found the executed action, not the command)"
            else:
                tag = " | NOT corrected"
        rng_txt = ""
        if prev != (r, c, th):                       # this step STARTED with a wrong estimated pose
            tr = self.true
            man = abs(tr[0] - prev[0]) + abs(tr[1] - prev[1])
            hd = (tr[2] - prev[2] + 180) % 360 - 180
            inr = man <= 1 and abs(hd) <= 15
            rec = self.eng.pose == tr
            key = "in" if inr else "out"
            self.rng_stat[key][1] += 1
            self.rng_stat[key][0] += int(rec)
            rng_txt = (f"\n      RANGE CHECK: actual pose is {man} cell(s) & {hd:+d}\u00b0 from previous estimate -> "
                       f"{'IN' if inr else 'OUT OF'} range -> "
                       f"{'RECOVERED (estimate = actual)' if rec else 'NOT recovered'}")
        self.logmsg(f"#{self.steps:03d} cmd={move}+{rot} | {out} | "
                    f"best={best[0]}+{best[1]} (perception match {score:.0%}) -> est={self.eng.pose} | "
                    f"{'map updated' if ok else 'LOST: map update skipped'}\n"
                    f"      error WITHOUT correction: {dr_pos:.2f} cells, {dr_hd}\u00b0  ->  "
                    f"error WITH correction: {d[0]:.2f} cells, {abs(d[3])}\u00b0{tag}{rng_txt}")
        self.refresh()

    # ---------- auto explore ----------
    def toggle_auto(self):
        self.auto = not self.auto
        self.auto_btn.config(text=f"Auto Explore: {'ON' if self.auto else 'OFF'}")
        if self.auto:
            self.auto_step()

    def auto_step(self):
        if not self.auto:
            return
        mv = self.frontier_move()
        if mv is None or self.steps > 400:
            self.auto = False
            self.auto_btn.config(text="Auto Explore: OFF")
            self.logmsg("Exploration finished.")
            return
        self.step(mv, "0°")
        self.root.after(250, self.auto_step)

    def frontier_move(self):
        r0, c0, _ = self.eng.pose
        L = self.eng.L

        def unk(r, c):
            return any(inside(r + a, c + b) and L[r + a][c + b] == 0.0
                       for a in OFF for b in OFF)

        if unk(r0, c0):
            return random.choice(list(MOVES)[1:])
        prev, q = {(r0, c0): None}, deque([(r0, c0)])
        while q:
            cur = q.popleft()
            if cur != (r0, c0) and unk(*cur):
                while prev[cur] != (r0, c0):
                    cur = prev[cur]
                d = (cur[0] - r0, cur[1] - c0)
                return next(k for k, v in MOVES.items() if v == d)
            for dr, dc in list(MOVES.values())[1:]:
                n = (cur[0] + dr, cur[1] + dc)
                if inside(*n) and n not in prev and L[n[0]][n[1]] < 0:
                    prev[n] = cur
                    q.append(n)
        return None

    # ---------- correction-range test ----------
    def range_info(self):
        """Actual pose relative to the estimate: (inside correction window?, cells apart (Manhattan), heading diff)."""
        est, t = self.eng.pose, self.true
        man = abs(t[0] - est[0]) + abs(t[1] - est[1])
        hd = (t[2] - est[2] + 180) % 360 - 180
        return (man <= 1 and abs(hd) <= 15), man, hd

    def inject(self, dr, dc, dth, flexible=False):
        """Put a deliberate error in the ESTIMATED pose: estimate = actual + (dr, dc, dth)."""
        t = self.true
        tries = [(dr, dc), (-dr, -dc), (dc, dr), (-dc, -dr)] if flexible else [(dr, dc)]
        for a, b in tries:
            r, c = t[0] + a, t[1] + b
            if inside(r, c) and self.world[r][c] == 0:
                self.eng.pose = (r, c, (t[2] + dth) % 360)
                self.last["dr"] = None
                inr = abs(a) + abs(b) <= 1 and abs(dth) <= 15
                self.logmsg(f"*** INJECTED ERROR: estimate = actual + ({a:+d},{b:+d},{dth:+d}\u00b0) -> "
                            f"{'INSIDE' if inr else 'OUTSIDE'} correction range "
                            f"(<=1 cell, <=15\u00b0). Now press Stay and watch.")
                self.refresh()
                return
        messagebox.showwarning("Cannot inject", "That offset falls outside the grid or on an obstacle.\n"
                               "Move the robot to a more open place and try again.")

    def inject_custom(self):
        try:
            self.inject(self.off_r.get(), self.off_c.get(), self.off_t.get())
        except tk.TclError:
            messagebox.showwarning("Invalid input", "Drow, Dcol, Dtheta must be whole numbers.")

    def pose_error(self):
        """(position error in cells, d_row, d_col, signed heading error in deg) = estimated - actual."""
        p, t = self.eng.pose, self.true
        dth = (p[2] - t[2] + 180) % 360 - 180
        return math.hypot(p[0] - t[0], p[1] - t[1]), p[0] - t[0], p[1] - t[1], dth

    def on_key(self, e):
        if isinstance(self.root.focus_get(), tk.Entry) or self.auto:
            return
        k = e.keysym
        mv = {"Up": "Up", "w": "Up", "Down": "Down", "s": "Down", "Left": "Left",
              "a": "Left", "Right": "Right", "d": "Right", "space": "Stay"}.get(k)
        if mv:
            self.step(mv)
        elif k in "123":
            self.rot_var.set(list(ROTS)[int(k) - 1])

    # ---------- drawing helpers ----------
    @staticmethod
    def rect(r, c):
        return (c * CELL + PAD, r * CELL + PAD, (c + 1) * CELL + PAD, (r + 1) * CELL + PAD)

    @staticmethod
    def gray(p):
        g = max(0, min(255, int(255 * (1 - p))))
        return f"#{g:02x}{g:02x}{g:02x}"

    def draw_pose(self, cv, pose, color, dashed=False):
        r, c, th = pose
        cx, cy = c * CELL + PAD + CELL / 2, r * CELL + PAD + CELL / 2
        t = math.radians(th)
        s, co = math.sin(t), math.cos(t)
        h = HALF + 0.5
        pts = []
        for i, j in ((-h, -h), (-h, h), (h, h), (h, -h)):
            pts += [cx + (j * co - i * s) * CELL, cy + (j * s + i * co) * CELL]
        if not dashed:
            cv.create_polygon(pts, outline="#e6b800", fill="", width=sc(2))
        rad = sc(8)
        cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, outline=color, width=sc(2),
                       fill="" if dashed else color, dash=(3, 2) if dashed else None)
        cv.create_line(cx, cy, cx + s * CELL * 0.6, cy - co * CELL * 0.6, fill="black", width=sc(2),
                       arrow="last")

    def grid_lines_map(self, cv, colfn):
        for r in range(N):
            for c in range(N):
                cv.create_rectangle(*self.rect(r, c), fill=colfn(r, c), outline="#bbb")

    # ---------- refresh ----------
    def refresh(self):
        L, eng = self.eng.L, self.eng
        pose, truth = eng.pose, self.true
        st = self.show_truth.get()

        # ACTUAL COMPLETE MAP
        self.c_act.delete("all")
        self.grid_lines_map(self.c_act, lambda r, c: ("black" if self.world[r][c] else "white")
                            if st else "#dddddd")
        if st:
            self.draw_pose(self.c_act, truth, "#1e70ff")

        # ESTIMATED COMPLETE MAP
        self.c_est.delete("all")
        self.grid_lines_map(self.c_est, lambda r, c: "#a0a0a0" if L[r][c] == 0.0
                            else self.gray(eng.p_occ(r, c)))
        if self.show_range.get():                    # correction window: cells reachable by the 5 moves
            for mdr, mdc in MOVES.values():
                rr, cc = pose[0] + mdr, pose[1] + mdc
                if inside(rr, cc):
                    x0, y0, x1, y1 = self.rect(rr, cc)
                    self.c_est.create_rectangle(x0 + sc(2), y0 + sc(2), x1 - sc(2), y1 - sc(2),
                                                outline="#00b7c7", width=sc(2), dash=(4, 3))
        self.draw_pose(self.c_est, pose, "#e02020")
        if st and (truth[0], truth[1]) != (pose[0], pose[1]):
            self.draw_pose(self.c_est, truth, "#1e70ff", dashed=True)
        dr = self.last.get("dr")
        if dr and inside(dr[0], dr[1]) and (dr[0], dr[1]) != (pose[0], pose[1]):
            self.draw_pose(self.c_est, dr, "#ff8800", dashed=True)     # pose WITHOUT correction

        self.draw_perception()
        self.draw_thumbs()
        self.update_table()

        # correction-range live check + proof table
        inr, man, hd = self.range_info()
        if man == 0 and hd == 0:
            self.range_lbl.config(text="No pose error (estimate = actual)", fg="#1a7f1a")
        elif inr:
            self.range_lbl.config(fg="#1a7f1a", text=f"IN RANGE: actual is {man} cell(s), {hd:+d} deg from estimate\n"
                                                     f"-> correction is possible")
        else:
            self.range_lbl.config(fg="#b00000", text=f"OUT OF RANGE: actual is {man} cell(s), {hd:+d} deg from estimate\n"
                                                     f"-> correction is impossible (true pose not in the 15 hypotheses)")
        ri, ro = self.rng_stat["in"], self.rng_stat["out"]
        self.stat_lbl.config(text=f"Steps that started with a wrong pose:\n"
                                  f"  IN range : recovered {ri[0]}/{ri[1]}\n"
                                  f"  OUT range: recovered {ro[0]}/{ro[1]}")

        # ESTIMATED POSE + ERROR IN POSE
        self.pose_lbl.config(text=f"row = {pose[0]}   col = {pose[1]}   θ = {pose[2]}°")
        dist, drow, dcol, dth = self.pose_error()
        self.pos_lbl.config(text=f"Position error: {dist:.2f} cells  (Δrow={drow:+d}, Δcol={dcol:+d})")
        self.head_lbl.config(text=f"Heading error : {abs(dth)}°  (est {pose[2]}° vs actual {truth[2]}°)")
        self.draw_err_slider(min(1.0, dist / (math.sqrt(2) * (N - 1))), abs(dth) / 180.0)

        known = sum(1 for r in range(N) for c in range(N) if L[r][c] != 0.0)
        ok = sum(1 for r in range(N) for c in range(N)
                 if L[r][c] != 0.0 and (L[r][c] > 0) == (self.world[r][c] == 1))
        mp = sum(h[0] for h in self.hist) / len(self.hist) if self.hist else 0.0
        mh = sum(h[1] for h in self.hist) / len(self.hist) if self.hist else 0.0
        self.status.config(text=(
            f"Seed {self.seed} | obstacles {self.k}% | step {self.steps} | mapped {known}/{N*N} | "
            f"map accuracy {ok / known:.0%} | mean pos error {mp:.2f} cells | mean heading error {mh:.0f}° | "
            f"random errors {self.n_err}: corrected {self.n_fix}"
            if known else ""))

    def draw_perception(self):
        cv, cs = self.c_per, sc(44)
        cv.delete("all")
        ox, oy = (self.SZ - 3 * cs) // 2, sc(30)
        cv.create_text(self.SZ // 2, sc(14), text="what the robot sees now (forward = up)",
                       font=("Arial", fs(8)))
        obs = self.last["obs"]
        m10, m4 = sc(10), sc(4)
        for i in OFF:
            for j in OFF:
                x0, y0 = ox + (j + 1) * cs, oy + (i + 1) * cs
                if i == 0 and j == 0:
                    cv.create_rectangle(x0, y0, x0 + cs, y0 + cs, fill="#cfe3ff", outline="#888")
                    cv.create_oval(x0 + m10, y0 + m10, x0 + cs - m10, y0 + cs - m10, fill="#e02020")
                    cv.create_line(x0 + cs / 2, y0 + cs / 2, x0 + cs / 2, y0 + m4, arrow="last",
                                   width=sc(2))
                else:
                    cv.create_rectangle(x0, y0, x0 + cs, y0 + cs,
                                        fill="black" if obs[(i, j)] else "white", outline="#888")

    def draw_thumbs(self):
        cv, tc = self.c_thm, self.TC
        cv.delete("all")
        x_base, y_base = sc(50), sc(18)
        for ci, rn in enumerate(ROTS):
            cv.create_text(x_base + ci * self.THW * 1.6 + self.THW * 0.8, sc(8), text=rn,
                           font=("Arial", fs(8), "bold"))
        table = self.last["table"]
        for ri, m in enumerate(MOVES):
            y0 = y_base + ri * self.THH
            cv.create_text(sc(24), y0 + 3 * tc / 2, text=m, font=("Arial", fs(8), "bold"))
            for ci, rn in enumerate(ROTS):
                x0 = x_base + ci * self.THW * 1.6 + sc(10)
                ent = table.get((m, rn))
                if ent is None:
                    cv.create_rectangle(x0, y0, x0 + 3 * tc, y0 + 3 * tc, fill="#ffdada",
                                        outline="#c88")
                    cv.create_text(x0 + 1.5 * tc, y0 + 1.5 * tc, text="X", fill="#c00",
                                   font=("Arial", fs(8), "bold"))
                    continue
                patch = ent[1]
                for i in OFF:
                    for j in OFF:
                        p = patch[(i, j)]
                        col = "#a0a0a0" if p is None else self.gray(p)
                        if i == 0 and j == 0:
                            col = "#e08080"
                        cv.create_rectangle(x0 + (j + 1) * tc, y0 + (i + 1) * tc,
                                            x0 + (j + 2) * tc, y0 + (i + 2) * tc,
                                            fill=col, outline="#999")
                border = "#00aa00" if (m, rn) == self.last["best"] else (
                    "#1e70ff" if (m, rn) == self.last["cmd"] else "")
                if border:
                    b = sc(2)
                    cv.create_rectangle(x0 - b, y0 - b, x0 + 3 * tc + b, y0 + 3 * tc + b,
                                        outline=border, width=sc(2))

    def update_table(self):
        table, best, cmd = self.last["table"], self.last["best"], self.last["cmd"]
        for key, lb in self.cells.items():
            ent = table.get(key)
            lb.config(text="-" if not table else ("X" if ent is None else ("<1%" if ent[0] < 0.005 else f"{ent[0]:.0%}")),
                      bg="#b6f5b6" if key == best else "white",
                      fg="#1e50d0" if key == cmd else "black")

    def draw_err_slider(self, pn, hn):
        cv = self.c_err
        cv.delete("all")
        x0, x1 = sc(70), sc(290)
        for label, e, y in (("Position", pn, sc(16)), ("Heading", hn, sc(46))):
            cv.create_text(sc(34), y, text=label, font=("Arial", fs(8), "bold"))
            cv.create_line(x0, y, x1, y, width=sc(4), fill="#999")
            cv.create_text(x0, y + sc(12), text="0", font=("Arial", fs(7)))
            cv.create_text(x1, y + sc(12), text="1", font=("Arial", fs(7)))
            cv.create_rectangle(x0, y - sc(3), x0 + e * (x1 - x0), y + sc(3), fill="#ff9d9d", outline="")
            x = x0 + e * (x1 - x0)
            cv.create_rectangle(x - sc(6), y - sc(10), x + sc(6), y + sc(10), fill="#e02020",
                                outline="black")


def build(scale):
    """Create a (hidden) window + app at the given scale."""
    set_scale(scale)
    root = tk.Tk()
    root.withdraw()                                  # no flicker while measuring / building
    root.option_add("*Font", ("Arial", fs(9)))       # bigger default font: buttons, labels, entry...
    main = tk.Frame(root)
    main.place(relx=0.5, rely=0.0, anchor="n")       # content centred at the top of the window
    app = App(root, main)
    root.update_idletasks()
    return root, main, app


if __name__ == "__main__":
    try:                                             # Windows: real pixels, no blurry bitmap scaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    if len(sys.argv) > 1:                            # manual scale: python slam_lab2_large.py 1.6
        try:
            scale = float(sys.argv[1])
        except ValueError:
            scale = 1.0
    else:                                            # auto: measure real layout size, fit the screen
        scale = 1.0
        for _ in range(3):
            root, main, app = build(scale)
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            rw, rh = main.winfo_reqwidth(), main.winfo_reqheight()
            root.destroy()
            new = scale * min((sw - 40) / rw, (sh - 130) / rh)   # leave room for title bar + taskbar
            done = abs(new - scale) < 0.02
            scale = new
            if done:
                break
        scale = max(0.8, scale * 0.98)

    root, main, app = build(scale)
    root.deiconify()
    try:
        root.state("zoomed")                         # maximise window (Windows)
    except tk.TclError:
        pass
    root.mainloop()
