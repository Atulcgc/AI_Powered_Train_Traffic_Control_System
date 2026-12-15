"""Live railway dashboard server. /api/live/* streams a running simulation (Server-Sent Events) with pause/speed/injection controls;
every finished day is saved to SQLite (db.py) and can be replayed from /api/runs."""
import json, os, threading, time, uuid
from flask import Flask, Response, jsonify, render_template, request
import db
from ppo_policy import load_policy
from railsim import Sim, load_timetable

app = Flask(__name__); db.init()
POLICY = load_policy()                     # trained PPO actor (ppo_model.npz)
TT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "timetable.csv")
LIVE = {}

class Live:
    """One live session = the chosen policy and an FCFS shadow run, advanced in lock-step on the same trains and the same injected events."""
    def __init__(s, p):
        s.p = p; kw = dict(maint=p["maint"], twoway=p["twoway"], disrupt=p["disrupt"], timetable=load_timetable(TT) if p["tt"] else None)
        s.cur = Sim(p["n"], p["load"], p["policy"], chooser=POLICY, **kw); s.base = Sim(p["n"], p["load"], "fcfs", **kw)
        s.t = 0.0; s.speed = p["speed"]; s.paused = False; s.done = False; s.run_id = None; s.lk = threading.Lock()

    def advance(s, dt):
        with s.lk:
            s.t += dt
            for sim in (s.cur, s.base):
                if s.t > sim.env.now: sim.env.run(until=s.t)
            if (s.cur.complete() and s.base.complete()) or s.t > 4000:
                s.done = True
                if s.cur.complete() and s.base.complete():
                    m = dict(delay=s.cur.avg_delay(), thr=s.cur.thr(), viol=s.cur.viol, dec_ms=(s.cur.dec_t / s.cur.dec_n * 1000) if s.cur.dec_n else None)
                    s.run_id = db.save_run(s.p, s.cur.payload(), m, dict(delay=s.base.avg_delay(), thr=s.base.thr()))

    def inject(s, kind):
        with s.lk:
            for sim in (s.cur, s.base): sim.inject(kind)

    def snapshot(s):
        with s.lk:
            c, b = s.cur, s.base; p = c.payload(live=True)
            fc = {t["id"] for t in c.trains if t["end"] is not None}; fb = {t["id"] for t in b.trains if t["end"] is not None}; both = fc & fb
            avg = lambda sim: sum(t["delay"] for t in sim.trains if t["id"] in both) / len(both) if both else None
            p["metrics"] = dict(delay=avg(c), thr=len(fc), viol=c.viol, dec_ms=(c.dec_t / c.dec_n * 1000) if c.dec_n else None)
            p["base"] = dict(delay=avg(b), thr=len(fb)); p["done"] = s.done; p["run_id"] = s.run_id; p["paused"] = s.paused
            return p

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/live/start", methods=["POST"])
def start():
    d = request.get_json(force=True)
    p = dict(n=max(2, min(12, int(d.get("n", 5)))), load=max(5, min(70, int(d.get("load", 30)))), policy=d.get("policy", "ppo"),
             twoway=bool(d.get("twoway", True)), disrupt=bool(d.get("disrupt", True)), tt=bool(d.get("tt")),
             maint=list(d.get("maint", [])), speed=float(d.get("speed", 40)))
    if p["policy"] == "ppo" and POLICY is None: return jsonify(error="ppo_model.npz not found - run: python train.py --seconds 300"), 400
    if p["tt"] and not os.path.exists(TT): return jsonify(error="timetable.csv not found"), 400
    sid = uuid.uuid4().hex[:8]; LIVE[sid] = Live(p)
    while len(LIVE) > 6: LIVE.pop(next(iter(LIVE)))
    return jsonify(sid=sid)

@app.route("/api/live/<sid>")
def stream(sid):
    L = LIVE.get(sid)
    if not L: return jsonify(error="no such session"), 404
    def gen():
        while True:
            if not L.paused and not L.done: L.advance(L.speed * 0.12)
            yield "data: " + json.dumps(L.snapshot()) + "\n\n"
            if L.done: break
            time.sleep(0.12)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.route("/api/live/<sid>/ctl", methods=["POST"])
def ctl(sid):
    L = LIVE.get(sid); d = request.get_json(force=True)
    if not L: return jsonify(error="no such session"), 404
    if "pause" in d: L.paused = bool(d["pause"])
    if "speed" in d: L.speed = max(1.0, min(1000.0, float(d["speed"])))
    if d.get("inject") in ("signal", "breakdown"): L.inject(d["inject"])
    return jsonify(ok=True)

@app.route("/api/runs")
def runs(): return jsonify(db.list_runs())

@app.route("/api/runs/<int:rid>")
def run(rid):
    r = db.load_run(rid); return (jsonify(r) if r else (jsonify(error="not found"), 404))

if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
