"""Fetch only the manually annotated part of L2-ARCTIC v5.0 (CC BY-NC 4.0) from a public mirror.

Reads each speaker zip by HTTP range requests and keeps annotation/*.TextGrid plus matching wavs.
Usage: python fetch-l2arctic-annotated.py OUT_DIR [SPEAKER ...]
"""
import io
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "cc02fd37197966e5de11ad737f7affd577c61992"
BASE = f"https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/{REV}"
SPK = ("ABA ASI BWC EBVS ERMS HJK HKK HQTV LXC MBMPS NCC NJS PNV RRBI SKA SVBI THV TLV TNI TXHC YBAA "
       "YDCK YKWK ZHAA").split()


class RangeFile(io.RawIOBase):
    def __init__(self, url, block=4 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, b):
        if b not in self.cache:
            lo, hi = b * self.block, min(self.size, (b + 1) * self.block) - 1
            for k in range(5):
                try:
                    q = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
                    data = urllib.request.urlopen(q, timeout=120).read()
                    assert len(data) == hi - lo + 1
                    break
                except Exception:
                    if k == 4:
                        raise
            if len(self.cache) > 8:
                self.cache.pop(next(iter(self.cache)))
            self.cache[b] = data
        return self.cache[b]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = b""
        while n > 0 and self.pos < self.size:
            d = self._get(self.pos // self.block)
            o = self.pos % self.block
            c = d[o:o + n]
            out += c
            self.pos += len(c)
            n -= len(c)
        return out


def fetch(spk, out):
    z = zipfile.ZipFile(RangeFile(f"{BASE}/{spk}.zip"))
    names = [n for n in z.namelist() if "__MACOSX" not in n and not Path(n).name.startswith("._")]
    ann = {Path(n).stem: n for n in names if "/annotation/" in n and n.endswith(".TextGrid")}
    wav = {Path(n).stem: n for n in names if "/wav/" in n and n.endswith(".wav")}
    todo = sorted([(ann[k], "annotation", k + ".TextGrid") for k in ann]
                  + [(wav[k], "wav", k + ".wav") for k in ann if k in wav], key=lambda t: z.getinfo(t[0]).header_offset)
    for name, sub, fn in todo:
        p = out / spk / sub / fn
        if p.exists() and p.stat().st_size == z.getinfo(name).file_size:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(z.read(name))
    return spk, len(ann), sum(k in wav for k in ann)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda s: fetch(s, out), sys.argv[2:] or SPK):
            print(*r, flush=True)
