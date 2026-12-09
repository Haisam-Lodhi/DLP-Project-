"""Run notebook stages (stages/sNN_*.py) in one shared namespace, as the notebook would. Usage: python run_stages.py 00 01 02"""
import sys, glob, time, traceback, os
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
here = os.path.dirname(os.path.abspath(__file__))
want = sys.argv[1:] or [os.path.basename(f)[1:3] for f in sorted(glob.glob(os.path.join(here, "stages", "s*.py")))]
g = {"__name__": "__main__"}
for w in want:
    f = glob.glob(os.path.join(here, "stages", f"s{w}_*.py"))[0]
    g["__file__"] = f
    t = time.time(); print(f"\n===== {os.path.basename(f)} =====", flush=True)
    exec(compile(open(f, encoding="utf-8").read(), f, "exec"), g)
    print(f"[{os.path.basename(f)} done in {time.time()-t:.1f}s]", flush=True)
