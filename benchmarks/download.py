"""Download and verify the public NPZ files listed in benchmarks/release.json.

Run python -m benchmarks.download --dataroot ./data from the repository root.
Add --verify-only for an offline integrity check. A local mismatch is an error.
"""

import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def release():
    """Return the pinned file list, independent of the working directory."""
    entries = json.loads(Path(__file__).with_name("release.json").read_text(encoding="utf-8"))
    seen = set()
    for item in entries:
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+\.npz", item["name"]) or item["name"] in seen
                or not re.fullmatch(r"[a-zA-Z0-9_-]+", item["id"])
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                or not isinstance(item["bytes"], int) or item["bytes"] <= 0):
            raise ValueError("Invalid release manifest")
        seen.add(item["name"])
    if not entries:
        raise ValueError("Empty release manifest")
    return entries


def verify(path, entry):
    """Check the complete archive before any NumPy or pickle deserialization."""
    path = Path(path)
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Size mismatch for {entry['name']}")
    if file_digest(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {entry['name']}")


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _transfer(stream, entry):
    url = "https://drive.usercontent.google.com/download?id=" + entry["id"] + "&export=download&confirm=t"
    size = entry["bytes"]
    for attempt in range(8):
        offset = stream.tell()
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if response.status == 206:
                    expected = f"bytes {offset}-{size - 1}/{size}"
                    if response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Unexpected byte range for {entry['name']}")
                elif response.status == 200:
                    # The server may ignore a Range request and resend the whole file.
                    stream.seek(0)
                    stream.truncate()
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError(f"Expected an NPZ download for {entry['name']}, received HTML")
                while block := response.read(512 * 1024):
                    if stream.tell() + len(block) > size:
                        raise ValueError(f"Download exceeds expected size for {entry['name']}")
                    stream.write(block)
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
        except (URLError, HTTPException, TimeoutError, ConnectionError):
            if attempt == 7:
                raise
        if stream.tell() == size:
            return
        if attempt < 7:
            time.sleep(min(2 ** attempt, 8))
    raise OSError(f"Incomplete download for {entry['name']}")


def obtain(root, entry, *, verify_only=False):
    """Install a verified file without replacing existing files, even on a race."""
    root = Path(root)
    target = root / entry["name"]
    if verify_only or target.exists() or target.is_symlink():
        verify(target, entry)
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        staged = Path(folder) / entry["name"]
        with staged.open("wb") as stream:
            _transfer(stream, entry)
        verify(staged, entry)
        os.link(staged, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--verify-only", action="store_true", help="Never download or write files")
    args = parser.parse_args()
    try:
        for item in release():
            obtain(args.dataroot, item, verify_only=args.verify_only)
            print(f"Verified {item['name']} ({item['bytes']} bytes)", flush=True)
    except (OSError, ValueError, HTTPException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
