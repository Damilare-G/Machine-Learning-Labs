"""One click in PyCharm: runs every Lab 9 step in order. Add --quick for a smoke test. Close other apps while it runs!"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["print_versions.py", "00_env_check.py", "02_latency.py", "03_throughput.py", "04_threads.py",
         "05_roofline.py", "06_energy.py", "07_compare_runtimes.py"]

if __name__ == "__main__":
    extra = [a for a in sys.argv[1:] if a in ("--quick", "--fake")]
    failed = []
    for step in STEPS:
        print(f"\n########## {step} ##########", flush=True)
        if subprocess.run([sys.executable, str(SRC / step), *extra]).returncode != 0:
            failed.append(step)
    print("\nAll Lab 9 steps finished." if not failed else f"\nFinished, but these steps failed: {failed}")
    print("Results are in lab09/results/")
