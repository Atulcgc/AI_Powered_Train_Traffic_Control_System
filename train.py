"""Train a PPO agent (pure NumPy) that decides HOLD-in-loop vs GO for a slower train when a faster one is behind it.
Run:  python train.py --seconds 600      (re-run to keep training; it resumes from ppo_ckpt.npz)
State  : 12 features (priorities, speeds, ETA of the faster train, time-gain estimate, usable free loops, load, remaining km,
         number of faster trains behind, trains queued for the next section, opposing traffic / disruption flag)
Action : 0 = go, 1 = hold in loop
Reward : at episode end, 10 * (FCFS avg delay - agent avg delay) / FCFS avg delay   (same train schedule for both)"""
import argparse, os, time
import numpy as np
from railsim import Sim, OBS_DIM, ST

D = os.path.dirname(os.path.abspath(__file__)); CK = os.path.join(D, "ppo_ckpt.npz"); OUT = os.path.join(D, "ppo_model.npz")

class Env:
    def reset(s, rng):
        while True:
            n = int(rng.integers(3, 9)); load = int(rng.integers(20, 61)); fail = bool(rng.random() < .5)
            maint = [ST[int(rng.integers(1, n - 1))][0]] if rng.random() < .3 else []
            seed = int(rng.integers(1, 10**6)); kw = dict(twoway=bool(rng.random() < .6), disrupt=bool(rng.random() < .6))
            s.base = Sim(n, load, "fcfs", fail, maint, seed, **kw).result()["metrics"]["delay"]
            s.sim = Sim(n, load, "ppo", fail, maint, seed, **kw)
            if s.sim.advance(): return s.sim.pending[0]
    def step(s, a):
        s.sim.act(a)
        if s.sim.advance(): return s.sim.pending[0], 0.0, False
        s.sim.env.run()
        if not s.sim.complete(): return np.zeros(OBS_DIM, np.float32), -5.0, True      # deadlock = heavy penalty
        return np.zeros(OBS_DIM, np.float32), 10 * (s.base - s.sim.avg_delay()) / max(s.base, 1), True

class MLP:
    def __init__(s, i, o, rng, h=64, last=1.0):
        s.p = [rng.standard_normal((i, h)) * np.sqrt(1 / i), np.zeros(h), rng.standard_normal((h, h)) * np.sqrt(1 / h), np.zeros(h),
               rng.standard_normal((h, o)) * 0.1 * last, np.zeros(o)]
    def fwd(s, X):
        a1 = np.tanh(X @ s.p[0] + s.p[1]); a2 = np.tanh(a1 @ s.p[2] + s.p[3]); s.c = (X, a1, a2); return a2 @ s.p[4] + s.p[5]
    def bwd(s, d):
        X, a1, a2 = s.c; d2 = (d @ s.p[4].T) * (1 - a2 ** 2); d1 = (d2 @ s.p[2].T) * (1 - a1 ** 2)
        return [X.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ d, d.sum(0)]

class Adam:
    def __init__(s, ps, lr=3e-4): s.ps, s.lr, s.m, s.v, s.t = ps, lr, [np.zeros_like(p) for p in ps], [np.zeros_like(p) for p in ps], 0
    def step(s, gs, maxn=0.5):
        nrm = np.sqrt(sum((g ** 2).sum() for g in gs)); gs = [g * min(1, maxn / (nrm + 1e-8)) for g in gs]; s.t += 1
        for p, g, m, v in zip(s.ps, gs, s.m, s.v):
            m[:] = .9 * m + .1 * g; v[:] = .999 * v + .001 * g * g
            p -= s.lr * (m / (1 - .9 ** s.t)) / (np.sqrt(v / (1 - .999 ** s.t)) + 1e-8)

def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def export(A): np.savez(OUT, **dict(zip(("w1", "b1", "w2", "b2", "w3", "b3"), A.p)))

def evaluate(A, k=40):
    rng = np.random.default_rng(999); e = Env(); res = []
    for _ in range(k):
        e.reset(rng); sim = e.sim; base = e.base; cfg = (sim.n, sim.load)
        ob = sim.pending[0]; done = False
        while not done: ob, r, done = e.step(int(np.argmax(A.fwd(ob[None])[0])))
        res.append((base, sim.avg_delay()))
    b, a = np.mean([r[0] for r in res]), np.mean([r[1] for r in res])
    print(f"EVAL {k} unseen configs: FCFS {b:.1f} min | PPO {a:.1f} min | reduction {(b - a) / b * 100:.1f}% | PPO better in {sum(r[1] < r[0] - .05 for r in res)}/{k}, worse in {sum(r[1] > r[0] + .05 for r in res)}/{k}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=int, default=600); ap.add_argument("--batch", type=int, default=1024); a_ = ap.parse_args()
    rng = np.random.default_rng(int(time.time())); A = MLP(OBS_DIM, 2, rng, last=0.1); C = MLP(OBS_DIM, 1, rng)
    if os.path.exists(CK):
        d = np.load(CK); A.p = [d[f"a{i}"] for i in range(6)]; C.p = [d[f"c{i}"] for i in range(6)]; print("resumed from checkpoint")
    oa, oc = Adam(A.p), Adam(C.p); env = Env(); t_end = time.time() + a_.seconds; it = 0
    while time.time() < t_end:
        O, Ac, Lp, G = [], [], [], []; rets = []
        while len(O) < a_.batch:                       # collect whole episodes
            ob = env.reset(rng); ep = []; done = False
            while not done:
                P = softmax(A.fwd(ob[None]))[0]; act = int(rng.random() < P[1]); ep.append((ob, act, np.log(P[act] + 1e-8)))
                ob, r, done = env.step(act)
            rets.append(r)
            for o, ac, lp in ep: O.append(o); Ac.append(ac); Lp.append(lp); G.append(r)   # gamma=1: every decision shares the final reward
        O, Ac, Lp, G = np.array(O), np.array(Ac), np.array(Lp), np.array(G); N = len(O)
        adv = G - C.fwd(O)[:, 0]; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(6):
            for idx in np.array_split(rng.permutation(N), max(1, N // 128)):
                X, ac, olp, ad, g = O[idx], Ac[idx], Lp[idx], adv[idx], G[idx]; n = len(idx)
                P = softmax(A.fwd(X)); lp = np.log(P[np.arange(n), ac] + 1e-8); ratio = np.exp(lp - olp)
                clip = ((ratio > 1.2) & (ad > 0)) | ((ratio < .8) & (ad < 0)); dlp = np.where(clip, 0, -ad * ratio) / n
                oh = np.eye(2)[ac]; H = -(P * np.log(P + 1e-8)).sum(1, keepdims=True)
                dz = dlp[:, None] * (oh - P) + 0.01 * P * (np.log(P + 1e-8) + H) / n
                oa.step(A.bwd(dz)); V = C.fwd(X); oc.step(C.bwd(0.5 * (V - g[:, None]) / n))
        it += 1; print(f"iter {it:3d}  episodes {len(rets):3d}  steps {N:5d}  mean reward {np.mean(rets):+.3f}  P(hold) {softmax(A.fwd(O))[:, 1].mean():.2f}", flush=True)
    np.savez(CK, **{**{f"a{i}": p for i, p in enumerate(A.p)}, **{f"c{i}": p for i, p in enumerate(C.p)}}); export(A); evaluate(A)
