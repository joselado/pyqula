"""Measure the scripts of examples/ and write the list that
test_examples_run.py reads. Run it from the repository root.

    measure.py <chunk> <nchunks> <timeout seconds> <output jsonl>
        runs every examples/**/main.py of the chunk once, from its own
        folder, and records its exit code and wall time as one JSON line.
        A stopped run continues where it was when called again.
    measure.py --status <jsonl> [<jsonl> ...]
        prints examples_status.tsv from the measured times: `run` for an
        example that exits with 0 in under RUN_BELOW seconds, `slow` for a
        longer one or a timeout, `fails` for one that raises. The `needs`
        rows of the present list are kept, since a missing dependency looks
        like a failure to this script. A `smoke` example that still runs
        in under RUN_BELOW seconds keeps its status."""
import json
import os
import subprocess
import sys

RUN_BELOW = 5. # seconds
HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "examples")


def all_examples():
    return sorted(os.path.relpath(d, EXAMPLES)
            for d, _, fs in os.walk(EXAMPLES) if "main.py" in fs)


def measure(chunk, nchunks, tmax, out):
    import time
    done = set()
    if os.path.exists(out): # continue a stopped run
        done = {json.loads(line)["example"] for line in open(out) if line.strip()}
    env = dict(os.environ, MPLBACKEND="Agg")
    names = all_examples()[chunk::nchunks]
    for name in names:
        if name in done: continue
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, "main.py"],
                    cwd=os.path.join(EXAMPLES, name), env=env,
                    capture_output=True, text=True, timeout=tmax,
                    stdin=subprocess.DEVNULL)
            code = r.returncode
            err = r.stderr.strip().splitlines()[-1:] if code else []
        except subprocess.TimeoutExpired:
            code, err = "timeout", []
        rec = dict(example=name, exit=code, seconds=round(time.time()-t0, 2),
                error=(err[0][:200] if err else ""))
        with open(out, "a") as f: f.write(json.dumps(rec)+"\n")
    print("done", len(names))


def status(files):
    old = {} # the present list, for its `needs` and `smoke` rows
    path = os.path.join(HERE, "examples_status.tsv")
    if os.path.exists(path):
        for line in open(path):
            if not line.strip() or line.startswith("#"): continue
            s, sec, name, note = (line.rstrip("\n").split("\t")+[""])[:4]
            old[name] = (s, sec, note)
    recs = {}
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line); recs[r["example"]] = r
    print("# status\tseconds\texample\tnote")
    for name in all_examples():
        if name in old and old[name][0] == "needs":
            print("needs\t%s\t%s\t%s" % (old[name][1], name, old[name][2]))
            continue
        if name not in recs:
            raise SystemExit("not measured: "+name)
        r = recs[name]
        note = " ".join(r["error"].split())
        if r["exit"] == 0:
            s = "run" if r["seconds"] < RUN_BELOW else "slow"
            if s == "run" and name in old and old[name][0] == "smoke": s = "smoke"
        elif r["exit"] == "timeout": s, note = "slow", "over the timeout of the measurement"
        else: s = "fails"
        print("%s\t%.1f\t%s\t%s" % (s, r["seconds"], name, note))


if __name__ == "__main__":
    if sys.argv[1] == "--status": status(sys.argv[2:])
    else: measure(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
