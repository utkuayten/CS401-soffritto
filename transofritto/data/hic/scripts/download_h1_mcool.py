#!/usr/bin/env python
"""Chunked, resumable downloader for the H1 primary 4DN mcool (round 2).

- URL / size / md5 come from DATASETS.json (4DN open-data S3).
- Preallocates the output file, downloads fixed-size chunks with HTTP Range over
  N concurrent aiohttp connections, writes each chunk at its offset with os.pwrite.
- Progress state (completed chunk indices) is persisted in a JSON sidecar so a
  re-run resumes only the missing chunks.
- At the end: size check + md5 check (md5 taken from DATASETS.json).

Usage:
  python download_h1_mcool.py [--connections 8] [--chunk-mb 32]
"""
import argparse, asyncio, hashlib, json, os, sys, time
import aiohttp

ROOT = "/Users/ozgun/ivmeX/Default Project/transofritto"
RAW_DIR = f"{ROOT}/data/hic/raw/H1"
URL = "https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/cc44f5a1-9d53-480a-99fb-b9a8573f2f26/4DNFI82R42AD.mcool"
SIZE = 10869863989
MD5 = "2ef8497e29532d31df16a787b13e9d0e"
OUT = f"{RAW_DIR}/4DNFI82R42AD.mcool"
STATE = f"{RAW_DIR}/.4DNFI82R42AD.download_state.json"
LOG = f"{RAW_DIR}/4DNFI82R42AD.download.log"

lock = asyncio.Lock() if hasattr(asyncio, "lock") else None


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


async def fetch_chunk(session, idx, start, end, fd, sem, stats, state):
    """Download bytes [start, end] (inclusive) and pwrite at `start`."""
    length = end - start + 1
    for attempt in range(1, 25):
        try:
            async with sem:
                hdr = {"Range": f"bytes={start}-{end}"}
                async with session.get(URL, headers=hdr) as r:
                    if r.status not in (200, 206):
                        raise aiohttp.ClientResponseError(r.request_info, r.history,
                                                          status=r.status, message="bad status")
                    buf = bytearray()
                    async for piece in r.content.iter_chunked(1 << 20):
                        buf.extend(piece)
            if len(buf) != length:
                raise IOError(f"short read {len(buf)} != {length}")
            os.pwrite(fd, bytes(buf), start)
            async with lock:
                state["done"].append(idx)
                stats["bytes"] += length
                stats["chunks"] += 1
                if stats["chunks"] % 10 == 0 or stats["chunks"] == stats["total_chunks"]:
                    save_state(state)
            return
        except Exception as e:  # noqa
            wait = min(2 ** attempt, 30)
            log(f"chunk {idx} attempt {attempt} failed: {type(e).__name__}: {e}; retry in {wait}s")
            await asyncio.sleep(wait)
    raise RuntimeError(f"chunk {idx} failed after retries")


_state_tmp = STATE + ".tmp"


def save_state(state):
    tmp = _state_tmp
    with open(tmp, "w") as fh:
        json.dump(state, fh)
    os.replace(tmp, STATE)


def md5_file(path, bufsize=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


async def main(connections, chunk_mb):
    global lock
    lock = asyncio.Lock()
    os.makedirs(RAW_DIR, exist_ok=True)
    chunk = chunk_mb * 1024 * 1024
    n_chunks = (SIZE + chunk - 1) // chunk

    # resume state
    if os.path.exists(STATE):
        state = json.load(open(STATE))
    else:
        state = {"url": URL, "size": SIZE, "chunk": chunk, "done": []}
    done = set(state["done"])

    # preallocate
    if not os.path.exists(OUT):
        with open(OUT, "wb") as fh:
            fh.truncate(SIZE)
    assert os.path.getsize(OUT) == SIZE, os.path.getsize(OUT)
    fd = os.open(OUT, os.O_RDWR)

    todo = [i for i in range(n_chunks) if i not in done]
    log(f"start: size={SIZE} chunk={chunk} chunks={n_chunks} already_done={len(done)} todo={len(todo)} conns={connections}")
    if not todo:
        os.close(fd)
        return

    sem = asyncio.Semaphore(connections)
    stats = {"bytes": 0, "chunks": 0, "total_chunks": len(todo)}
    t0 = time.time()
    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60, sock_read=180)
    connector = aiohttp.TCPConnector(limit=connections + 2, force_close=False)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = []
        for i in todo:
            s = i * chunk
            e = min(SIZE - 1, s + chunk - 1)
            tasks.append(asyncio.create_task(fetch_chunk(session, i, s, e, fd, sem, stats, state)))
        # progress reporter
        async def reporter():
            last_t = time.time(); last_b = 0
            while True:
                await asyncio.sleep(15)
                now = time.time()
                rate = (stats["bytes"] - last_b) / max(now - last_t, 1e-9) / 1e6
                avg = stats["bytes"] / max(now - t0, 1e-9) / 1e6
                log(f"progress: {stats['chunks']}/{len(todo)} chunks, {stats['bytes']/1e9:.2f} GB, "
                    f"instant {rate:.1f} MB/s, avg {avg:.1f} MB/s, elapsed {now-t0:.0f}s")
                last_t, last_b = now, stats["bytes"]
                if all(t.done() for t in tasks):
                    break
        rep = asyncio.create_task(reporter())
        await asyncio.gather(*tasks)
        rep.cancel()
    os.close(fd)
    dt = time.time() - t0
    log(f"download complete: {stats['bytes']} bytes in {dt:.1f}s = {stats['bytes']/dt/1e6:.2f} MB/s")
    save_state(state)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if a.verify_only:
        sz = os.path.getsize(OUT)
        print("size", sz, "expected", SIZE, "match", sz == SIZE)
        t0 = time.time()
        m = md5_file(OUT)
        print("md5", m, "expected", MD5, "match", m == MD5, f"({time.time()-t0:.1f}s)")
        sys.exit(0 if (sz == SIZE and m == MD5) else 1)
    asyncio.run(main(a.connections, a.chunk_mb))
    sz = os.path.getsize(OUT)
    t0 = time.time()
    m = md5_file(OUT)
    ok = (sz == SIZE and m == MD5)
    log(f"verify: size={sz} (match={sz==SIZE}) md5={m} (match={m==MD5}) md5_time={time.time()-t0:.1f}s")
    if not ok:
        log("VERIFY FAILED - keeping chunks marked done; delete state sidecar and file to restart from scratch")
        sys.exit(2)
    log("VERIFY OK")
