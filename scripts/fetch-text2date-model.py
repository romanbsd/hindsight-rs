#!/usr/bin/env python3
"""Install the pinned public text2date weights without installing Python packages."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import tempfile
import urllib.request
import zipfile

URL = (
    "https://files.pythonhosted.org/packages/37/e2/"
    "1f61f8c98f31418eb8ba62b2ef35d866caa82e5a7954843a0a4f17e0cb41/"
    "text2date-0.1.3-py3-none-any.whl"
)
WHEEL = "c6059b6847c58483a75a9a0212a20a81656b592262dc5cb039f1c80ab881d4b7"
MODEL = "bd61e6805f3e41a7a0b4800d847123d013b29b02f45852cdf07a2acf997c1147"
FILENAME = "text2date-0.1.3.safetensors"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def main():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cache / "hindsight" / FILENAME)
    path = parser.parse_args().output
    if path.is_file() and checksum(path.read_bytes()) == MODEL:
        print(path)
        return
    with urllib.request.urlopen(URL, timeout=45) as download:
        wheel = download.read(10 * 1024 * 1024)
    if checksum(wheel) != WHEEL:
        raise SystemExit("Downloaded text2date wheel checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        model = archive.read("text2date/weights/model.safetensors")
    if checksum(model) != MODEL:
        raise SystemExit("Extracted model checksum mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        try:
            temporary.write(model)
            temporary.close()
            Path(temporary.name).replace(path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
    print(path)


if __name__ == "__main__":
    main()
