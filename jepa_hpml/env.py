"""Record the code and hardware state a run was produced with.

Running ``python3 -m jepa_hpml.env`` prints the git state of this repo and the
upstream submodule as JSON. Packaging scripts save it as ``.git-state.json``
for machines that receive the code without ``.git`` (e.g. Colab uploads).
"""

import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone

from .upstream import REPO_ROOT, UPSTREAM_DIR

GIT_STATE_FILE = REPO_ROOT / ".git-state.json"


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def git_state():
    """Commit and dirty flag for this repo and ``upstream/``."""
    try:
        return {
            name: {
                "commit": _git(path, "rev-parse", "HEAD"),
                "dirty": bool(_git(path, "status", "--porcelain")),
            }
            for name, path in (("repo", REPO_ROOT), ("upstream", UPSTREAM_DIR))
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        if GIT_STATE_FILE.exists():
            return json.loads(GIT_STATE_FILE.read_text())
        return None


def _nvidia_driver():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return out.splitlines()[0].strip()
    except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
        return None


def collect_run_info(argv=None):
    """Everything needed to tell two runs' environments apart."""
    import peft
    import torch
    import transformers

    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "memory_gb": round(props.total_memory / 1e9, 1),
            "count": torch.cuda.device_count(),
            "driver": _nvidia_driver(),
        }
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "argv": list(argv if argv is not None else sys.argv),
        "git": git_state(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpu": gpu,
    }


if __name__ == "__main__":
    print(json.dumps(git_state(), indent=2))
