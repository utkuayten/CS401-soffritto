#!/usr/bin/env python
"""Parallel chunked HTTP(S) downloader with resume (HTTP Range + threads).

Usage:
  hic_download.py URL OUT [--conns 6] [--chunk-mb 32] [--md5 EXPECTED] [--md5out FILE]

- Preallocates OUT; each worker fetches fixed-size chunks with Range requests and
  writes them at their offset (pwrite). Chunks already present in a resumable
  state file (*.dlstate) are skipped, so rerunning the same command resumes.
- After completion: verifies final size and (optionally) md5. Writes md5 to
  <OUT>.md5 in `md5sum`-like format ("<md5>  <basename>").
"""
import argparse, hashlib, json, os, sys, threading, time, queue
import urllib.request

def head_size(url, timeout=60):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers.get("Content-Length", -1)), r.headers.get("Accept-Ranges", "")

def fetch_chunk(url, start, end, timeout=300, tries=6):
    """Return bytes for [start, end] inclusive."""
    last_exc = None
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end-start+1}")
            return data
        except Exception as e:  # noqa
            last_exc = e
            time.sleep(min(2 ** t, 20))
    raise RuntimeError(f"chunk {start}-{end} failed: {last_exc}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--conns", type=int, default=6)
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--md5", default=None)
    ap.add_argument("--timeout", type=int, default=300)
    a = ap.parse_args()

    size, ar = head_size(a.url)
    print(f"[dl] url={a.url}\n[dl] content-length={size} accept-ranges={ar!r} out={a.out}", flush=True)
    if size <= 0:
        raise SystemExit("no content-length")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    statef = a.out + ".dlstate"
    state = {"url": a.url, "size": size, "done": []}
    if os.path.exists(statef):
        try:
            state = json.load(open(statef))
        except Exception:
            pass
    if not os.path.exists(a.out) or os.path.getsize(a.out) != size:
        with open(a.out, "wb") as f:
            f.truncate(size)
        state = {"url": a.url, "size": size, "done": []}

    done = set(state.get("done", []))
    chunk = a.chunk_mb * 1024 * 1024
    starts = [s for s in range(0, size, chunk) if s not in done]
    q = queue.Queue()
    for s in starts:
        q.put(s)
    lock = threading.Lock()
    t0 = time.time()
    got = [0]
    errs = []

    def worker():
        fd = os.open(a.out, os.O_WRONLY)
        while True:
            try:
                s = q.get_nowait()
            except queue.Empty:
                break
            e = min(s + chunk - 1, size - 1)
            try:
                data = fetch_chunk(a.url, s, e, timeout=a.timeout)
                os.pwrite(fd, data, s)
                with lock:
                    got[0] += len(data)
                    done.add(s)
                    if len(done) % 10 == 0 or len(done) == len(starts):
                        el = time.time() - t0
                        print(f"[dl] {len(done)}/{len(starts)} chunks, {got[0]/1e6:.0f} MB in {el:.0f}s = {got[0]/1e6/max(el,1e-9):.1f} MB/s", flush=True)
                        json.dump({"url": a.url, "size": size, "done": sorted(done)}, open(statef, "w"))
            except Exception as ex:  # noqa
                with lock:
                    errs.append((s, str(ex)))
                print(f"[dl] ERROR chunk {s}: {ex}", flush=True)
        os.close(fd)

    ths = [threading.Thread(target=worker) for _ in range(a.conns)]
    for t in ths: t.start()
    for t in ths: t.join()
    el = time.time() - t0
    print(f"[dl] finished {len(done)}/{len(starts)} new chunks in {el:.0f}s ({got[0]/1e6/max(el,1e-9):.1f} MB/s), size={os.path.getsize(a.out)}", flush=True)
    if errs or len(done) != len(set(range(0, size, chunk))):
        print(f"[dl] INCOMPLETE: {len(errs)} errors; rerun to resume", flush=True)
        json.dump({"url": a.url, "size": size, "done": sorted(done)}, open(statef, "w"))
        sys.exit(2)
    # md5
    h = hashlib.md5()
    with open(a.out, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    md5 = h.hexdigest()
    with open(a.out + ".md5", "w") as f:
        f.write(f"{md5}  {os.path.basename(a.out)}\n")
    print(f"[dl] md5={md5}", flush=True)
    if a.md5 and a.md5 != md5:
        print(f"[dl] MD5 MISMATCH expected {a.md5}", flush=True)
        sys.exit(3)
    if os.path.exists(statef):
        os.remove(statef)

if __name__ == "__main__":
    main()
