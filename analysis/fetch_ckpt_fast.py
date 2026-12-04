#!/usr/bin/env python3
"""Finish the TimesFM 1.0-200m checkpoint download via a faster mirror.

huggingface.co throttles this host to ~0.04 MB/s; hf-mirror.com serves the same
repo at ~1.2 MB/s per connection. This fetches the remaining byte range in
parallel chunks and stitches them onto the bytes already on disk.
"""
import os
import sys
import threading
import time

import requests

NAME = "google/timesfm-1.0-200m-pytorch"
FILE = "torch_model.ckpt"
HOSTS = ["https://hf-mirror.com", "https://huggingface.co"]
DST = ("/Users/njoki/Desktop/Stuff/Doing/Projects/Masters Thesis/PDFM/models/"
       "timesfm-1.0-200m-pytorch/torch_model.ckpt")
PART = DST + ".partial"
TOTAL = 814370168
CHUNK = 4 * 1024 * 1024
WORKERS = 8
HEAD = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


def url(host):
    return f"{host}/{NAME}/resolve/main/{FILE}"


def have_bytes():
    return os.path.getsize(PART) if os.path.exists(PART) else 0


def fetch_range(host, start, end, out_path, retries=6):
    """Download [start, end] into out_path."""
    for attempt in range(retries):
        try:
            r = requests.get(url(host), headers={**HEAD, "Range": f"bytes={start}-{end}"},
                             stream=True, timeout=(15, 90))
            if r.status_code not in (200, 206):
                time.sleep(2 + attempt * 2)
                continue
            with open(out_path, "wb") as f:
                for c in r.iter_content(262144):
                    f.write(c)
            r.close()
            if os.path.getsize(out_path) == end - start + 1:
                return True
        except Exception:
            time.sleep(2 + attempt * 2)
    return False


def main():
    total = TOTAL
    start_at = have_bytes()
    if start_at >= total:
        print("already complete", flush=True)
        os.replace(PART, DST)
        print("DOWNLOAD_COMPLETE", flush=True)
        return 0
    print(f"have {start_at}/{total} ({100*start_at/total:.1f}%), "
          f"fetching remaining {total-start_at} bytes", flush=True)

    ranges = [(s, min(s + CHUNK - 1, total - 1))
              for s in range(start_at, total, CHUNK)]
    print(f"{len(ranges)} chunks across {WORKERS} workers", flush=True)

    tmpdir = PART + ".chunks"
    os.makedirs(tmpdir, exist_ok=True)
    done = [0]
    lock = threading.Lock()

    def worker(jobs):
        for i, (s, e) in enumerate(jobs):
            out = os.path.join(tmpdir, f"{s:012d}_{e:012d}")
            if os.path.exists(out) and os.path.getsize(out) == e - s + 1:
                with lock:
                    done[0] += 1
                continue
            ok = False
            for host in HOSTS:
                if fetch_range(host, s, e, out):
                    ok = True
                    break
            with lock:
                if ok:
                    done[0] += 1
                print(f"  chunk {done[0]}/{len(ranges)} "
                      f"({'ok' if ok else 'FAILED'} {s}-{e})", flush=True)

    jobs = [[] for _ in range(WORKERS)]
    for i, r in enumerate(ranges):
        jobs[i % WORKERS].append(r)
    threads = [threading.Thread(target=worker, args=(j,)) for j in jobs if j]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"chunks done in {time.time()-t0:.0f}s", flush=True)

    # stitch in order
    with open(PART, "ab") as out:
        for s, e in ranges:
            p = os.path.join(tmpdir, f"{s:012d}_{e:012d}")
            if not os.path.exists(p):
                print(f"MISSING chunk {s}-{e}", flush=True)
                return 1
            with open(p, "rb") as f:
                out.write(f.read())
            os.remove(p)

    size = os.path.getsize(PART)
    print(f"stitched size {size} (expected {total})", flush=True)
    if size == total:
        os.replace(PART, DST)
        print("DOWNLOAD_COMPLETE", flush=True)
        return 0
    print("SIZE_MISMATCH", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())