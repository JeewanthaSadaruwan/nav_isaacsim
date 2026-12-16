"""List the file names inside a remote LHPR-VLN batch zip by reading only its central directory
(HTTP range requests); the image data itself is never downloaded."""
import io, os, sys, zipfile, gzip, requests

class RangeFile(io.RawIOBase):
    def __init__(self, url, headers):
        self.s = requests.Session(); self.s.headers.update(headers)
        r = self.s.head(url, allow_redirects=True); r.raise_for_status()
        self.url, self.size, self.pos, self.fetched = r.url, int(r.headers["Content-Length"]), 0, 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}); r.raise_for_status()
        assert r.status_code == 206, r.status_code
        self.pos += len(r.content); self.fetched += len(r.content); return r.content
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

def names(batch, out_dir):
    out = os.path.join(out_dir, f"{batch}_names.txt.gz")
    if os.path.exists(out):
        return [l.rstrip("\n") for l in gzip.open(out, "rt")]
    tok = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
    f = RangeFile(f"https://huggingface.co/datasets/Starry123/LHPR-VLN/resolve/main/{batch}.zip",
                  {"Authorization": f"Bearer {tok}"})
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=8 << 20))
    ns = z.namelist()
    with gzip.open(out, "wt") as g:
        g.write("\n".join(ns) + "\n")
    print(f"{batch}: {len(ns)} entries, zip size {f.size/1e9:.1f} GB, fetched only {f.fetched/1e6:.1f} MB", file=sys.stderr)
    return ns

if __name__ == "__main__":
    out = os.path.expanduser("~/jeewan_space/nav_isaac_sim/downloads/gt_actions")
    for b in sys.argv[1:]:
        ns = names(b, out); print(b, len(ns)); print("\n".join(ns[:5]))
