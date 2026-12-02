"""HTTP-range reader for the COG-BCI Zenodo zips (increment 105): read single members without downloading the archive."""
import io
import urllib.request
import zipfile

REC = "https://zenodo.org/api/records/7413650/files"


class RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=90)
        self.size = int(r.headers["Content-Range"].split("/")[-1]); r.close()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o)
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        for attempt in range(4):
            try:
                d = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}), timeout=180).read()
                break
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    raise
        self.pos += len(d)
        return d

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


def open_subject(sub: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RangeFile(f"{REC}/sub-{sub:02d}.zip/content"), buffer_size=1 << 16))
