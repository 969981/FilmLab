"""Update check against the GitHub releases of FilmLab.

Only public, anonymous GitHub API calls are made (no account, no personal data): the latest
release's tag, notes and installer files. Installers are downloaded to a temp folder, checked
against the sizes GitHub reports, then started; the installer replaces the running app.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

from . import __version__

REPO = "RC014/FilmLab"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
UA = {"User-Agent": "FilmLab-updater", "Accept": "application/vnd.github+json"}


def parse_version(s):
    """'v1.2.10' -> (1, 2, 10); anything unparsable -> (0,)."""
    m = re.findall(r"\d+", str(s or ""))
    return tuple(int(x) for x in m[:4]) if m else (0,)


def is_newer(remote, local=__version__):
    return parse_version(remote) > parse_version(local)


def latest_release(timeout=8.0):
    """Latest published release, or None if it cannot be reached."""
    req = urllib.request.Request(API, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return dict(tag=d.get("tag_name", ""), name=d.get("name") or d.get("tag_name", ""),
                notes=d.get("body") or "", url=d.get("html_url", ""),
                assets={a["name"]: (a["browser_download_url"], int(a.get("size", 0)))
                        for a in d.get("assets", [])})


def edition():
    """'full' when this build carries the local AI (PyTorch), else 'light'."""
    try:
        from .ai import local_ai_available
        return "full" if local_ai_available() else "light"
    except Exception:
        return "light"


def installer_files(release, flavor):
    """The installer files of one edition: the setup .exe plus, for the full edition, its .bin
    slices (all must sit in the same folder). Empty if the release lacks them."""
    ver = release["tag"].lstrip("vV")
    exe = f"FilmLab-Setup-{ver}-{flavor}.exe"
    if exe not in release["assets"]:
        return []
    names = [exe] + sorted(n for n in release["assets"]
                           if n.startswith(f"FilmLab-Setup-{ver}-{flavor}-") and n.endswith(".bin"))
    return [(n,) + release["assets"][n] for n in names]


def download(files, progress=None, cancelled=lambda: False, chunk=1 << 20):
    """Download installer files into a temp folder. progress(done_bytes, total_bytes, name).
    Returns the setup .exe path, or None if cancelled. Raises on network/size errors."""
    dest = os.path.join(tempfile.gettempdir(), "FilmLab-update")
    os.makedirs(dest, exist_ok=True)
    total = sum(f[2] for f in files)
    done = 0
    for name, url, size in files:
        path = os.path.join(dest, name)
        if os.path.exists(path) and os.path.getsize(path) == size:     # already downloaded
            done += size
            if progress:
                progress(done, total, name)
            continue
        part = path + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            while True:
                if cancelled():
                    f.close()
                    os.remove(part)
                    return None
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if progress:
                    progress(done, total, name)
        if os.path.getsize(part) != size:
            os.remove(part)
            raise RuntimeError(f"{name}: download incomplete, please try again.")
        os.replace(part, path)
    return os.path.join(dest, files[0][0])


def launch_installer(exe):
    """Start the installer detached from this process (the app then quits so it can be replaced)."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([exe], cwd=os.path.dirname(exe), creationflags=flags, close_fds=True)
