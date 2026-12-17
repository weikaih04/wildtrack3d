import io, urllib.request, urllib.error, zipfile, sys
class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.pos = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD')); self.size = int(r.headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        end = min(self.size, self.pos + n) - 1
        r = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'}))
        b = r.read(); self.pos += len(b); return b
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)
def open_zip(url): return zipfile.ZipFile(io.BufferedReader(HTTPFile(url), buffer_size=1 << 20))
if __name__ == '__main__':
    z = open_zip(sys.argv[1]); il = z.infolist(); print(len(il), 'entries')
    for i in il[:int(sys.argv[2]) if len(sys.argv) > 2 else 15]: print(i.file_size, i.compress_type, i.filename)

import random, struct, time, zlib
_final = {}


def _open(url, hdr):
    """GET with Range via the redirected (CDN) URL cached per repo URL, so most requests skip the rate-limited
    HF resolve endpoint; retries 429/5xx with backoff and refreshes the cached URL on 403/404/expiry."""
    for attempt in range(12):
        target = _final.get(url, url)
        try:
            r = urllib.request.urlopen(urllib.request.Request(target, headers=hdr), timeout=600)
            if target == url:
                _final[url] = r.geturl()
            return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410) and target != url:
                _final.pop(url, None); continue
            if e.code == 429 or e.code >= 500:
                time.sleep(min(300, 5 * 2 ** attempt) * (0.5 + random.random())); continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            _final.pop(url, None); time.sleep(5 * (attempt + 1))
    raise IOError(f'{url}: gave up after retries')


def member_bytes(url, info):
    """Fetch one member's data with two range requests (local header, then data) and inflate it."""
    rng = lambda a, b: _open(url, {'Range': f'bytes={a}-{b}'})
    h = rng(info.header_offset, info.header_offset + 29)
    n, e = struct.unpack('<HH', h[26:30])
    start = info.header_offset + 30 + n + e
    data = rng(start, start + info.compress_size - 1) if info.compress_size else b''
    if info.compress_type == 8:
        data = zlib.decompress(data, -15)
    if len(data) != info.file_size or (zlib.crc32(data) & 0xffffffff) != info.CRC:
        raise IOError(f'{info.filename}: bad size/CRC')
    return data
