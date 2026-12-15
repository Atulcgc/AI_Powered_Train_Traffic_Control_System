"""Railway section model: NetworkX graph + SimPy discrete-event simulation (single line, two-way traffic).
Policies: 'fcfs' (first come first served), 'ai' (rule-based look-ahead), 'ppo' (learned hold/go decision)."""
import csv, math, random, time
import networkx as nx, numpy as np, simpy

ST = [("DLI","Delhi Jn.",0),("GZB","Ghaziabad",20),("HPU","Hapur Jn.",60),("AMRO","Amroha",130),
      ("MB","Moradabad",170),("BE","Bareilly",250),("SPN","Shahjahanpur",320),("LKO","Lucknow",430),
      ("CNB","Kanpur",500),("ALD","Prayagraj",620),("MGS","Mughalsarai",730),("HWH","Howrah",800)]
# name, priority, speed km/h, kind, mix weight, train length m, acceleration m/s2
TYPES = [("Rajdhani Exp",3,110,"premium",.2,550,.5),("Shatabdi Exp",3,100,"premium",.1,550,.5),
         ("Ranikhet Exp",2,80,"premium",.25,550,.45),("Iron Ore",1,45,"cargo",.2,700,.15),("Coal Cargo",1,50,"cargo",.25,700,.15)]
DWELL, BLOCK_KM, LENS, SLOW = 2, 10, [750, 750, 650, 650], 0.6   # LENS = loop line lengths (m) at every station
HOLD_MAX, HOLD_WIN, HOLD_K = 60, 20, 0.1   # rule-based policy knobs
PPO_WIN, OBS_DIM = 40, 12

def stop_loss(v, a):   # minutes lost to braking (0.7 m/s2) and accelerating (a) for one stop
    u = v / 3.6; return (u / (2 * a) + u / (2 * 0.7)) / 60

def build_graph(n, maint):
    G = nx.Graph()
    for k in range(n):
        c, name, km = ST[k]; lens = LENS[:-1] if c in maint else LENS
        G.add_node(c, name=name, km=km, total=len(LENS), loops=len(lens), lens=lens)
    codes = list(G.nodes)
    for a, b in zip(codes, codes[1:]): G.add_edge(a, b, km=G.nodes[b]["km"] - G.nodes[a]["km"])
    return G

def load_timetable(path):   # CSV columns: departure_min,type,direction(up/down) -> use your own real timetable here
    with open(path) as f:
        return sorted(((float(r["departure_min"]), next(t for t in TYPES if t[0] == r["type"].strip()),
                        1 if r["direction"].strip().lower() == "up" else -1) for r in csv.DictReader(f)), key=lambda x: x[0])

class Sim:
    def __init__(s, n, load, policy, fail=False, maint=(), seed=42, chooser=None, twoway=False, disrupt=False, timetable=None):
        s.n, s.policy, s.chooser = n, policy, chooser; s.t_wall = time.perf_counter(); s.pending = None
        s.viol = 0; s.holds = []; s.dec_t = s.dec_n = 0
        s.G = build_graph(n, set(maint)); s.codes = list(s.G.nodes); s.km = [s.G.nodes[c]["km"] for c in s.codes]
        s.env = simpy.Environment()
        # edge = station-to-station section, split into ~10 km blocks (capacity 1). Opposing trains never share a section.
        s.blocks = [[simpy.PriorityResource(s.env, 1) for _ in range(max(1, math.ceil((s.km[i+1]-s.km[i]) / BLOCK_KM)))] for i in range(n - 1)]
        s.lines = [[(simpy.Resource(s.env, 1), ln) for ln in s.G.nodes[c]["lens"]] for c in s.codes]   # loop lines with lengths
        s.lock = [[0, 0] for _ in range(n - 1)]; s.wait = [[] for _ in range(n - 1)]; s.wev = [[] for _ in range(n - 1)]
        s.blocked = [0.0] * (n - 1)
        s.log = [(0, "i", "AI Engine booted successfully. Stabilized baseline parameters.")]
        rnd = random.Random(seed); dr = random.Random(seed + 7777)
        specs = timetable or [(t0, rnd.choices(TYPES, [w[4] for w in TYPES])[0], rnd.choice((1, -1)) if twoway else 1)
                              for t0 in sorted(rnd.uniform(0, 1380) for _ in range(load))]
        s.load = len(specs); s.trains = []
        for k, (t0, ty, d) in enumerate(specs):
            nm, p, v, kind, _, ln, acc = ty; dw = DWELL + stop_loss(v, acc)
            free = (s.km[-1] - s.km[0]) / v * 60 + dw * (n - 2)          # timetable running time
            late = dr.expovariate(1 / 15) if disrupt and dr.random() < .2 else 0
            bd = (dr.randrange(n - 1), dr.uniform(15, 45)) if disrupt and dr.random() < .06 else None
            s.trains.append(dict(id=k, name=nm, num=12000 + k, p=p, v=v, kind=kind, len=ln, dw=dw, d=d, route=list(range(n))[::d],
                                 t0=t0, start=t0 + late, traj=[], path=[], blk=None, edge=None, at=None, dep=-1, delay=0, end=None, free=free, stall=0, bd=bd, wt=0))
        s.slow = []
        for e in range(n - 1):
            if disrupt and dr.random() < .2: ts = dr.uniform(300, 1100); s.slow.append((e, ts, ts + 120))
        s.mid = (n - 1) // 2
        for tr in s.trains: s.env.process(s.run(tr))
        if fail: s.env.process(s.failure())

    # ---------- helpers ----------
    def limit(s, e): return SLOW if any(ed == e and a <= s.env.now < b for ed, a, b in s.slow) else 1
    def gain(s, tr, o, j):
        rem = s.km[-1] - s.km[j] if tr["d"] == 1 else s.km[j] - s.km[0]
        return rem * 60 * (1 / tr["v"] - 1 / o["v"])
    def cands(s, tr, k, j, win, cb):
        """Higher-priority trains in the same direction, behind us, reaching station j within `win` minutes."""
        out = []
        for o in s.trains:
            if o is tr or o["d"] != tr["d"] or o["p"] < tr["p"] + 1 or not o["traj"] or o["end"] is not None or o["dep"] >= k: continue
            t_l, s_l = o["traj"][-1]
            eta = t_l + abs(s.km[j] - s.km[s_l]) / o["v"] * 60 + o["dw"] * max(0, abs(j - s_l) - 1)
            if eta > s.env.now + win: continue
            if cb and HOLD_K * s.gain(tr, o, j) < max(0, eta - s.env.now) + tr["dw"]: continue
            out.append((eta, o))
        return out
    def cand(s, tr, k, j, win, cb):
        c = s.cands(tr, k, j, win, cb); return min(c, key=lambda x: x[0])[1] if c else None
    def free_line(s, j, tr):
        ok = [R for R, ln in s.lines[j] if R.count == 0 and ln >= tr["len"]]; return (ok[0], len(ok)) if ok else (None, 0)
    def obs(s, tr, o, k, j, nfree):
        e2 = min(j, tr["route"][k + 1]); L = s.lock[e2]; now = s.env.now
        dis = any(now < b for b in s.blocked) or any(a <= now < b for e, a, b in s.slow)
        rem = (s.km[-1] - s.km[j]) if tr["d"] == 1 else (s.km[j] - s.km[0])
        return np.array([tr["p"] / 3, o["p"] / 3, tr["v"] / 110, o["v"] / 110, max(0, s.eta(o, j) - now) / PPO_WIN, s.gain(tr, o, j) / 200,
                         nfree / 4, s.load / 60, rem / s.km[-1], len(s.cands(tr, k, j, PPO_WIN, False)) / 3, len(s.wait[e2]) / 4,
                         float(L[1] > 0 and L[0] != tr["d"]) * 0.5 + float(dis) * 0.5], dtype=np.float32)
    def eta(s, o, j):
        t_l, s_l = o["traj"][-1]; return t_l + abs(s.km[j] - s.km[s_l]) / o["v"] * 60 + o["dw"] * max(0, abs(j - s_l) - 1)

    def decide(s, ob):   # generator: answers at once (inference) or pauses for an RL step (training)
        if s.chooser is not None:
            t = time.perf_counter(); a = s.chooser(ob); s.dec_t += time.perf_counter() - t; s.dec_n += 1; return a
        ev = s.env.event(); s.pending = (ob, ev); a = yield ev; return a
    def act(s, a): ob, ev = s.pending; s.pending = None; ev.succeed(a)
    def advance(s):
        while s.pending is None:
            if s.env.peek() == math.inf: return False
            s.env.step()
        return True

    # ---------- single-line section access (no two opposing trains in one section) ----------
    def rank(s, tr): return (0 if s.policy == "fcfs" else -tr["p"], tr["wt"], tr["id"])
    def can(s, tr, e):
        L = s.lock[e]
        return s.env.now >= s.blocked[e] and not (L[1] > 0 and L[0] != tr["d"]) and min(s.wait[e], key=s.rank) is tr
    def wake(s, e):
        evs, s.wev[e] = s.wev[e], []
        for ev in evs: ev.succeed()
    def enter(s, tr, e):
        tr["wt"] = s.env.now; s.wait[e].append(tr)
        while not s.can(tr, e): ev = s.env.event(); s.wev[e].append(ev); yield ev
        s.wait[e].remove(tr); s.lock[e][0] = tr["d"]; s.lock[e][1] += 1; s.wake(e)

    # ---------- train process ----------
    def run(s, tr):
        env, n, route = s.env, s.n, tr["route"]
        yield env.timeout(tr["start"]); tr["traj"].append((env.now, route[0])); tr["path"].append((env.now, route[0])); tr["at"] = route[0]
        if tr["start"] > tr["t0"] + 0.5: s.log.append((env.now, "!", f"{tr['name']} {tr['num']} departed {tr['start']-tr['t0']:.0f} min late (disruption)."))
        for k in range(n - 1):
            a, b = route[k], route[k + 1]; e = min(a, b); segs = s.blocks[e] if tr["d"] == 1 else s.blocks[e][::-1]
            yield from s.enter(tr, e)
            km = s.km[e + 1] - s.km[e]; prev = None
            for bi, blk in enumerate(segs):
                rq = blk.request(priority=0 if s.policy == "fcfs" else -tr["p"]); yield rq
                if blk.count > 1: s.viol += 1
                if prev: prev[0].release(prev[1])
                f0 = a + tr["d"] * bi / len(segs); tr["path"].append((env.now, f0))     # exact position at the start of every block
                if bi == 0: tr["traj"].append((env.now, a)); tr["at"] = None; tr["edge"] = e; tr["dep"] = k
                prev = (blk, rq); extra, tr["stall"] = tr["stall"], 0
                if bi == 0 and tr["bd"] and tr["bd"][0] == e:
                    extra += tr["bd"][1]; s.log.append((env.now, "!", f"{tr['name']} {tr['num']} breakdown: stopped {tr['bd'][1]:.0f} min.")); tr["bd"] = None
                if extra: yield env.timeout(extra); tr["path"].append((env.now, f0))       # stopped (breakdown)
                dur = km / len(segs) / (tr["v"] * s.limit(e)) * 60; tr["blk"] = (env.now, dur, f0, a + tr["d"] * (bi + 1) / len(segs))
                yield env.timeout(dur)
            prev[0].release(prev[1]); s.lock[e][1] -= 1; tr["edge"] = None; tr["at"] = b; tr["traj"].append((env.now, b)); tr["path"].append((env.now, b)); s.wake(e)
            if k + 1 < n - 1: yield from s.station(tr, k + 1, b)
        tr["end"] = env.now; tr["delay"] = max(0, env.now - tr["t0"] - tr["free"])

    def station(s, tr, k, j):
        env, f, line = s.env, None, None
        if s.policy in ("ai", "ppo"):
            line, nfree = s.free_line(j, tr)          # a loop line long enough for this train
            if line is not None:
                if s.policy == "ai": f = s.cand(tr, k, j, HOLD_WIN, True)
                else:
                    f = s.cand(tr, k, j, PPO_WIN, False)
                    if f:
                        a = yield from s.decide(s.obs(tr, f, k, j, nfree))
                        if a != 1: f = None
        if f:
            with line.request() as lr:
                yield lr; h = dict(st=j, t0=round(env.now, 1), t1=None, train=tr["id"]); s.holds.append(h); w = 0
                s.log.append((env.now, "P", f"{f['name']} {f['num']} priority corridor protected: {tr['name']} {tr['num']} held in {s.codes[j]} loop"
                              + (" (PPO decision)." if s.policy == "ppo" else ".")))
                while w < HOLD_MAX and (s.cand(tr, k, j, HOLD_WIN, True) if s.policy == "ai" else (f["dep"] < k and f["end"] is None)):
                    yield env.timeout(1); w += 1
                h["t1"] = round(env.now, 1)
        yield env.timeout(tr["dw"])

    # ---------- disruptions / live injection ----------
    def unblock(s, e, d): yield s.env.timeout(d); s.wake(e)
    def failure(s): yield s.env.timeout(480); s.inject("signal")
    def inject(s, kind, dur=20):
        now = s.env.now
        if kind == "signal":
            e = s.mid; s.blocked[e] = now + dur; s.env.process(s.unblock(e, dur))
            s.log.append((now, "!", f"Signal failure on {s.codes[e]}-{s.codes[e+1]} section: {dur}-min lag. "
                          + ("Re-optimising dispatch." if s.policy != "fcfs" else "FCFS cannot re-prioritise.")))
        else:
            run = [t for t in s.trains if t["traj"] and t["end"] is None]; mv = [t for t in run if t["edge"] is not None]
            if run: t = (mv or run)[0]; t["stall"] += dur; s.log.append((now, "!", f"{t['name']} {t['num']} breakdown: {dur} min stoppage."))

    # ---------- results ----------
    def complete(s): return all(t["end"] is not None for t in s.trains)
    def avg_delay(s): return sum(t["delay"] for t in s.trains) / max(1, len(s.trains))
    def thr(s): return sum(1 for t in s.trains if t["end"] is not None and t["end"] <= 1440)
    def payload(s, live=False):
        now = s.env.now; out = []
        for t in s.trains:
            tj = [[round(a, 1), round(b, 3)] for a, b in t["path"]]
            if live and t["path"] and t["end"] is None:   # extend the path to the train's exact current position
                pos = t["path"][-1][1]
                if t["edge"] is not None and t["blk"]:
                    tb, dur, f0, f1 = t["blk"]; pos = f0 + (f1 - f0) * min(1, (now - tb) / dur)
                tj.append([round(now, 1), round(pos, 3)])
            out.append(dict(id=t["id"], name=t["name"], kind=t["kind"], d=t["d"], delay=round(t["delay"], 2), traj=tj))
        return dict(stations=[dict(code=c, **s.G.nodes[c]) for c in s.codes], trains=out, holds=s.holds, t=round(now, 1),
                    log=[dict(t=round(t, 1), k=k, m=m) for t, k, m in sorted(s.log)], blocked=[e for e in range(s.n - 1) if now < s.blocked[e]])
    def result(s):
        s.env.run(); p = s.payload()
        p["metrics"] = dict(delay=s.avg_delay(), thr=s.thr(), viol=s.viol, dec_ms=(s.dec_t / s.dec_n * 1000) if s.dec_n else None)
        return p
