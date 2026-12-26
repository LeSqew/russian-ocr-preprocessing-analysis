import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
import psutil
import onnxruntime as ort


def query(*args):
    if shutil.which(args[0]):
        return subprocess.run(args, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    info = dict(
        os=platform.platform(),
        python=platform.python_version(),
        architecture=platform.machine(),
        cpu=query("powershell", "-NoProfile", "(Get-CimInstance Win32_Processor).Name")
        or platform.processor(),
        threads=os.cpu_count(),
        ram_gib=round(psutil.virtual_memory().total / 2**30, 2),
        free_gib=round(shutil.disk_usage(".").free / 2**30, 2),
        gpu=query(
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"
        ),
        cuda_driver=next(
            (s.strip(" |") for s in (query("nvidia-smi") or "").splitlines() if "CUDA Version" in s),
            None,
        ),
        apple_silicon=platform.system() == "Darwin" and platform.machine() == "arm64",
        mps_supported_by_ort=False,
        providers=ort.get_available_providers(),
        ort=ort.__version__,
        git=query("git", "--version"),
        gh=query("gh", "--version"),
        libreoffice=bool(shutil.which("soffice")),
        word=(
            Path(os.getenv("ProgramFiles", "")) / "Microsoft Office/root/Office16/WINWORD.EXE"
        ).exists(),
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/environment.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info)
