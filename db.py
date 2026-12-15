"""SQLite persistence: every finished live run is saved (runs, trains, arrival/departure events, holds, AI log) for history and replay."""
import json, os, sqlite3, time
from railsim import build_graph

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "railway.db")
def conn(): c = sqlite3.connect(PATH); c.row_factory = sqlite3.Row; return c

def init():
    with conn() as c:
        c.executescript("""
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, created TEXT, n INT, load INT, policy TEXT, twoway INT, disrupt INT, maint TEXT,
  avg_delay REAL, base_delay REAL, thr INT, base_thr INT, violations INT, dec_ms REAL);
CREATE TABLE IF NOT EXISTS trains(run_id INT, train_id INT, name TEXT, kind TEXT, dir INT, delay REAL);
CREATE TABLE IF NOT EXISTS events(run_id INT, train_id INT, seq INT, t REAL, station REAL);   -- arrival/departure times
CREATE TABLE IF NOT EXISTS holds(run_id INT, train_id INT, station INT, t0 REAL, t1 REAL);
CREATE TABLE IF NOT EXISTS logs(run_id INT, t REAL, kind TEXT, msg TEXT);""")

def save_run(p, pay, m, b):
    with conn() as c:
        rid = c.execute("INSERT INTO runs(created,n,load,policy,twoway,disrupt,maint,avg_delay,base_delay,thr,base_thr,violations,dec_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), p["n"], len(pay["trains"]), p["policy"], int(p["twoway"]), int(p["disrupt"]), json.dumps(p["maint"]),
             m["delay"], b["delay"], m["thr"], b["thr"], m["viol"], m["dec_ms"])).lastrowid
        c.executemany("INSERT INTO trains VALUES(?,?,?,?,?,?)", [(rid, t["id"], t["name"], t["kind"], t["d"], t["delay"]) for t in pay["trains"]])
        c.executemany("INSERT INTO events VALUES(?,?,?,?,?)", [(rid, t["id"], i, a, st) for t in pay["trains"] for i, (a, st) in enumerate(t["traj"])])
        c.executemany("INSERT INTO holds VALUES(?,?,?,?,?)", [(rid, h["train"], h["st"], h["t0"], h["t1"]) for h in pay["holds"]])
        c.executemany("INSERT INTO logs VALUES(?,?,?,?)", [(rid, l["t"], l["k"], l["m"]) for l in pay["log"]])
        return rid

def list_runs(limit=12):
    with conn() as c: return [dict(r) for r in c.execute("SELECT id,created,n,load,policy,twoway,disrupt,avg_delay,base_delay,thr,base_thr FROM runs ORDER BY id DESC LIMIT ?", (limit,))]

def load_run(rid):
    with conn() as c:
        r = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if not r: return None
        G = build_graph(r["n"], set(json.loads(r["maint"]))); trains = []
        for t in c.execute("SELECT * FROM trains WHERE run_id=? ORDER BY train_id", (rid,)):
            ev = c.execute("SELECT t,station FROM events WHERE run_id=? AND train_id=? ORDER BY seq", (rid, t["train_id"])).fetchall()
            trains.append(dict(id=t["train_id"], name=t["name"], kind=t["kind"], d=t["dir"], delay=t["delay"], traj=[[e["t"], e["station"]] for e in ev]))
        holds = [dict(train=h["train_id"], st=h["station"], t0=h["t0"], t1=h["t1"]) for h in c.execute("SELECT * FROM holds WHERE run_id=?", (rid,))]
        log = [dict(t=l["t"], k=l["kind"], m=l["msg"]) for l in c.execute("SELECT * FROM logs WHERE run_id=? ORDER BY t", (rid,))]
    end = max(t["traj"][-1][0] for t in trains)
    return dict(stations=[dict(code=c_, **G.nodes[c_]) for c_ in G.nodes], trains=trains, holds=holds, log=log, blocked=[], t=end, endT=end, replay=True,
                metrics=dict(delay=r["avg_delay"], thr=r["thr"], viol=r["violations"], dec_ms=r["dec_ms"]), base=dict(delay=r["base_delay"], thr=r["base_thr"]))
