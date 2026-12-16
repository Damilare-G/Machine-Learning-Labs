"""Global rule: print Python and all library versions. Writes results/versions.txt as UTF-8 (no PowerShell '>')."""
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results" / "versions.txt"


def main():
    lines = [f"Python: {sys.version}", f"Platform: {platform.platform()}", f"Machine: {platform.machine()}"]
    req = ROOT / "requirements.txt"
    names = [l.split("==")[0].strip() for l in req.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")] if req.exists() else []
    for n in sorted(set(names + ["PyYAML"]), key=str.lower):
        try:
            lines.append(f"{n}=={metadata.version(n)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{n}: NOT INSTALLED")
    try:
        import torch
        lines.append(f"quantized engines supported: {torch.backends.quantized.supported_engines}")
    except Exception as e:
        lines.append(f"torch import failed: {e}")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
