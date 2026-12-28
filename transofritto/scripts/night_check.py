#!/usr/bin/env python
"""Night supervisor check for the Optuna study `hic_hybrid`.

Prints a one-line status and appends it to transofritto/runs/night_supervisor.log.
Read-only: inspects processes, the nohup log and the sqlite study via optuna.load_study.
"""
import os
import re
import subprocess
import sys
from datetime import datetime

PROJ = "/Users/ozgun/ivmeX/Default Project/transofritto"
STORAGE = "sqlite:////Users/ozgun/ivmeX/Default Project/transofritto/runs/optuna_hic_hybrid.db"
LOG = os.path.join(PROJ, "runs", "optuna_hic_hybrid.nohup.log")
SUP = os.path.join(PROJ, "runs", "night_supervisor.log")


def proc_alive():
    # NOTE: macOS `pgrep -a` does NOT print command lines; use ps and filter here.
    out = subprocess.run(["ps", "-eo", "pid,command"], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if "hic_hybrid/optuna_search.py" in cmd and "python" in cmd and "caffeinate" not in cmd \
                and "night_check" not in cmd and "ps -eo" not in cmd:
            pids.append(pid)
    return pids


def main():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pids = proc_alive()
    try:
        s = optuna.load_study(study_name="hic_hybrid", storage=STORAGE)
        trials = [(t.number, t.state.name, t.value) for t in s.trials]
    except Exception as e:  # study may not exist yet
        trials = []
        print("load_study error:", e)
    done = [t for t in trials if t[1] == "COMPLETE"]
    pruned = [t for t in trials if t[1] == "PRUNED"]
    failed = [t for t in trials if t[1] == "FAILED"]
    running = [t for t in trials if t[1] == "RUNNING"]
    best = min(done, key=lambda t: t[2]) if done else None
    nerr = 0
    tb = 0
    last_epoch = ""
    if os.path.isfile(LOG):
        txt = open(LOG, errors="replace").read()
        nerr = len(re.findall(r"Traceback|Error|Exception", txt))
        tb = txt.count("Traceback")
        ep = re.findall(r"\[epoch (\d+/\d+)\].*?val_kl=([0-9.]+)", txt)
        if ep:
            last_epoch = f"last_epoch={ep[-1][0]} val_kl={ep[-1][1]}"
    try:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", pids[0]], capture_output=True, text=True).stdout.strip() if pids else ""
    except Exception:
        rss = ""
    mem = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    mfree = re.findall(r"System-wide memory free percentage: (\d+)%", mem)
    line = (f"{now} alive={'yes pid ' + ','.join(pids) if pids else 'NO'} "
            f"trials={len(trials)} complete={len(done)} pruned={len(pruned)} failed={len(failed)} "
            f"running={[t[0] for t in running]} best={None if best is None else (best[0], round(best[2], 5))} "
            f"err_in_log={nerr} tracebacks={tb} rss_mb={int(rss)//1024 if rss else ''} "
            f"mem_free_pct={mfree[0] if mfree else ''} {last_epoch}")
    print(line)
    with open(SUP, "a") as f:
        f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
