"""Fetch only the needed part of MOT17 from the official server.

MOT17.zip is 5.9 GB because it holds every image three times, once per public detector.
The server supports HTTP range requests, so this reads the ZIP index remotely and downloads
one copy of the seven training sequences.
"""

import io
import ssl
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import certifi

URL = "https://motchallenge.net/data/MOT17.zip"
SEQUENCES = ("02", "04", "05", "09", "10", "11", "13")


class RemoteFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched in cached blocks."""

    BLOCK = 8 << 20

    def __init__(self, url):
        self.url, self.position = url, 0
        self.context = ssl.create_default_context(cafile=certifi.where())
        self.block = lru_cache(maxsize=3)(self._fetch)
        with self._open(0, 0) as response:
            self.length = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def _open(self, first, last):
        headers = {"Range": f"bytes={first}-{last}", "User-Agent": "Mozilla/5.0"}
        request = urllib.request.Request(self.url, headers=headers)
        response = urllib.request.urlopen(request, timeout=60, context=self.context)
        if response.status != 206:
            raise OSError("server does not support partial downloads")
        return response

    def _fetch(self, index):
        first = index * self.BLOCK
        last = min(first + self.BLOCK, self.length) - 1
        for attempt in range(4):
            try:
                with self._open(first, last) as response:
                    data = response.read()
                if len(data) == last - first + 1:
                    return data
            except OSError:
                if attempt == 3:
                    raise
        raise OSError(f"incomplete block {index}")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.length)[whence]
        return self.position

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.position + size, self.length)
        parts = []
        while self.position < end:
            index, start = divmod(self.position, self.BLOCK)
            piece = self.block(index)[start : start + end - self.position]
            parts.append(piece)
            self.position += len(piece)
        return b"".join(parts)


def download_sequence(number: str, root: Path) -> Path:
    name = f"MOT17-{number}-FRCNN"
    target, done = Path(root) / name, Path(root) / name / ".complete"
    if done.exists():
        return target
    with zipfile.ZipFile(RemoteFile(URL)) as archive:
        members = [m for m in archive.infolist() if f"/train/{name}/" in m.filename]
        if not members:
            raise FileNotFoundError(name)
        for member in members:
            relative = Path(member.filename.split(f"/{name}/", 1)[1])
            if member.is_dir() or ".." in relative.parts or relative.is_absolute():
                continue
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))  # zipfile checks the CRC
    done.touch()
    return target


def download(root: Path, sequences=SEQUENCES, workers=4):
    with ThreadPoolExecutor(workers) as pool:
        for path in pool.map(lambda s: download_sequence(s, root), sequences):
            print(f"ready: {path}", flush=True)
