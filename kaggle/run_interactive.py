"""Runs kaggle/train.py inside an interactive Kaggle session (GPU T4 x2), used for the Part-I first training.
Order: (1) first full training on 2 GPUs -> model.pt + metrics.json, (2) 1-GPU vs 2-GPU epoch benchmark -> bench.json.
Started from the Kaggle console with:
  import urllib.request as u; exec(u.urlopen("https://raw.githubusercontent.com/Abdullah-Abid1/pdc-a2-fa23-bcs-006/main/kaggle/run_interactive.py").read())
"""
import re, subprocess, sys, urllib.request

URL = "https://raw.githubusercontent.com/Abdullah-Abid1/pdc-a2-fa23-bcs-006/main/kaggle/train.py"
urllib.request.urlretrieve(URL, "/kaggle/working/train.py")
SRC = open("/kaggle/working/train.py").read()


def run(run_line):
    code = re.sub(r"^RUN = .*$", run_line, SRC, count=1, flags=re.M)
    open("/kaggle/working/train.py", "w").write(code)
    p = subprocess.Popen([sys.executable, "-u", "/kaggle/working/train.py"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open("/kaggle/working/run_log.txt", "a") as log:
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line); log.flush()
    if p.wait() != 0:
        raise SystemExit("train.py failed")


run('RUN = {"mode": "auto", "batch": "none", "model_version": "v1"}')      # first training (no model.pt yet)
print(open("/kaggle/working/metrics.json").read(), flush=True)
run('RUN = {"mode": "bench", "batch": "none", "model_version": "bench"}')  # warm-cache 1 vs 2 GPU epoch
print(open("/kaggle/working/bench.json").read(), flush=True)
print("ALL DONE", flush=True)
