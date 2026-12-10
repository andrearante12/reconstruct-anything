"""Read individual members out of a large zip file on a web server without downloading the archive.

A zip's table of contents sits at its end, and each member can be located and read independently, so
HTTP range requests are enough.
"""

import io
import urllib.request
import zipfile


class HttpFile(io.RawIOBase):
    """A read-only, seekable file object backed by HTTP range requests."""

    def __init__(self, url: str, block: int = 256 << 10):
        self.url = url
        self.block = block
        self.pos = 0
        self.cache = {}
        self.bytes_fetched = 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _range(self, start: int, stop: int) -> bytes:
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop - 1}"})
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(request, timeout=60).read()
                break
            except OSError:
                if attempt == 3:
                    raise
        self.bytes_fetched += len(data)
        return data

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n > self.block:  # a big read (the table of contents): one request, not cached
            data = self._range(self.pos, self.pos + n)
            self.pos += len(data)
            return data
        out = bytearray()
        while n > 0:
            index, offset = divmod(self.pos, self.block)
            if index not in self.cache:
                if len(self.cache) > 64:
                    self.cache.clear()
                start = index * self.block
                self.cache[index] = self._range(start, min(start + self.block, self.size))
            piece = self.cache[index][offset : offset + n]
            out += piece
            self.pos += len(piece)
            n -= len(piece)
        return bytes(out)


def open_remote_zip(url: str) -> tuple:
    """Returns (zipfile.ZipFile, HttpFile). Only the table of contents is fetched up front."""
    f = HttpFile(url)
    return zipfile.ZipFile(f), f
