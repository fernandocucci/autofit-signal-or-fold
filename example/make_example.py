"""Cut a finished Autofit session down to a small folder that the gate can replay with no account and no tokens.

  python example/make_example.py ~/.autofit/sessions/806daf 10000

Keeps a random sample of the rows, the lookup rows that join to them, and each train.py with its data path made relative.
"""
import glob, os, shutil, sys
import pandas as pd

src, n = os.path.expanduser(sys.argv[1]) + "/work", int(sys.argv[2])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session", "work")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(f"{out}/data")
train = pd.read_csv(f"{src}/train.csv").sample(n, random_state=0).sort_index()
train.to_csv(f"{out}/train.csv", index=False)
for t in glob.glob(f"{src}/data/*.csv"):  # ponytail: assumes every lookup table joins on `id`, true for the flights session
    df = pd.read_csv(t, dtype=str)
    df[df["id"].isin(set(train["id"].astype(str)))].to_csv(f"{out}/data/{os.path.basename(t)}", index=False)
for s in sorted(glob.glob(f"{src}/experiments_*/[0-9]*_*/train.py")):
    d = f"{out}/experiments_example/{os.path.basename(os.path.dirname(s))}"
    os.makedirs(d)
    open(f"{d}/train.py", "w").write(open(s).read().replace(f"{src}/data/", "data/"))  # the gate runs each script from work/
print(f"{len(train)} rows, {sum(len(f) for _, _, f in os.walk(out))} files in {out}")
