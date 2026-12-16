"""One click in PyCharm: runs every Lab 8 step in order. Add --quick for a smoke test (small data subsets)."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
STEPS = ["print_versions.py", "01_manual_quant.py", "02_dynamic.py", "03_static.py", "04_onnx.py", "05_variants.py"]

if __name__ == "__main__":
    extra = [a for a in sys.argv[1:] if a == "--quick"]
    for step in STEPS:
        print(f"\n########## {step} ##########", flush=True)
        subprocess.run([sys.executable, str(SRC / step), *extra], check=True)
    print("\nAll Lab 8 steps finished. Results are in lab08/results/")
