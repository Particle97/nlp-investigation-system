"""Run the app on a disposable copy of the data (demo / examiner use).

    python -m nlpinv.app_sandbox                 # copy data -> data/app_sandbox, run streamlit on it, check, delete copy
    python -m nlpinv.app_sandbox --keep          # keep the copy afterwards (e.g. to inspect an uploaded doc)
    python -m nlpinv.app_sandbox --port 8502

Steps: hash the main data (paths.raw, paths.index, paths.sources) -> copy them into the sandbox folder -> run
`streamlit run app.py -- --config <sandbox>/config.yaml` until you stop it (Ctrl+C) -> hash the main data again and
print whether it is unchanged -> delete the sandbox (only a folder this tool created: it carries a marker file).
Uploads in the app therefore go to the copy and never modify data/raw or data/index.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import app_support as A

MARKER = ".app_sandbox"


def remove_sandbox(dest: Path) -> None:
    """Delete a sandbox folder, refusing any folder without the marker this tool writes."""
    if not dest.exists():
        return
    if not (dest / MARKER).exists():
        raise SystemExit(f"{dest} exists but was not created by nlpinv.app_sandbox (no {MARKER}); not deleting it")
    shutil.rmtree(dest)


def streamlit_cmd(config_path: Path, port: int, app: str = "app.py") -> list[str]:
    # headless: no first-run e-mail prompt (it would block an unattended start) and no auto-opened browser tab
    return [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(port), "--server.headless", "true",
            "--", "--config", config_path.as_posix()]


def run(config: str = "config.yaml", dest: str | Path = "data/app_sandbox", port: int = 8501, keep: bool = False,
        launch: Callable[[list[str]], None] | None = None) -> dict:
    cfg = A.load_app_config(config)
    dest = Path(dest)
    remove_sandbox(dest)                       # a leftover sandbox from an earlier --keep run is replaced
    before = A.hash_data(cfg)
    print(f"main data: {before['n_files']} files, digest {before['digest'][:16]}", flush=True)
    sb_config = A.make_sandbox(cfg, dest, config)
    (dest / MARKER).write_text("created by python -m nlpinv.app_sandbox; safe to delete\n", encoding="utf-8")
    print(f"sandbox: {dest} (config {sb_config})", flush=True)
    print(f"open http://localhost:{port} in a browser; stop the app with Ctrl+C", flush=True)
    launch = launch or (lambda cmd: subprocess.run(cmd, check=False))
    try:
        launch(streamlit_cmd(sb_config, port))
    except KeyboardInterrupt:
        pass
    after = A.hash_data(cfg)
    res = A.compare_hashes(before, after)
    print(json.dumps({k: res[k] for k in ("unchanged", "digest_before", "digest_after", "changed", "missing", "added")},
                     indent=1), flush=True)
    if not keep:
        remove_sandbox(dest)
        print(f"removed {dest}", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the Streamlit app on a disposable copy of the data")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dest", default="data/app_sandbox")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--keep", action="store_true", help="keep the sandbox folder afterwards")
    a = ap.parse_args(argv)
    res = run(a.config, a.dest, a.port, a.keep)
    raise SystemExit(0 if res["unchanged"] else 1)


if __name__ == "__main__":
    main()
