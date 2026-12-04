#!/usr/bin/env python3
"""Resume the TimesFM 1.0-200m checkpoint with a stall-resistant range loop.

HF's hub client stalls silently on this link; plain curl crawls. This fetches with
explicit Range requests, appends to a .partial file, and reconnects whenever the
stream goes quiet, so progress is never lost.
"""
import os
import sys
import time

import requests

URL = "https://huggingface.co/google/timesfm-1.0-200m-pytorch/resolve/main/torch_model.ckpt"
DST = "/Users/njoki/Desktop/Stuff/Doing/Projects/Masters Thesis/PDFM/models/timesfm-1.0-200m-pytorch/torch_model.ckpt"
PART = DST + ".partial"
TOTAL = 814370168

# seed from the hub's own partial if we have one
seed = None
cache = os.path.join(os.path.dirname(DST), ".cache", "huggingface", "download")
if os.path.isdir(cache):
    for f in os.listdir(cache):
        if f.endswith(".incomplete"):
            p = os.path.join(cache, f)
            if os.path.getsize(p) > (os.path.getsize(PART) if os.path.exists(PART) else 0):
                seed = p
if seed and not os.path.exists(PART):
    os.rename(seed, PART)
    print(f"seeded from {seed}", flush=True)

HEAD = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}
attempt = 0
while True:
    have = os.path.getsize(PART) if os.path.exists(PART) else 0
    if have >= TOTAL:
        break
    attempt += 1
    if attempt > 200:
        print("giving up after 200 attempts", flush=True)
        sys.exit(1)
    print(f"[{attempt}] resuming at {have}/{TOTAL} ({100*have/TOTAL:.1f}%)", flush=True)
    try:
        r = requests.get(URL, headers={**HEAD, "Range": f"bytes={have}-"},
                         stream=True, timeout=(20, 60))
        if r.status_code not in (200, 206):
            print("  bad status", r.status_code, flush=True)
            time.sleep(5)
            continue
        mode = "ab" if r.status_code == 206 else "wb"
        last = time.time()
        with open(PART, mode) as f:
            for chunk in r.iter_content(1024 * 256):
                if chunk:
                    f.write(chunk)
                    last = time.time()
                elif time.time() - last > 45:
                    print("  stall detected, reconnecting", flush=True)
                    break
        r.close()
    except Exception as e:
        print("  err", type(e).__name__, e, flush=True)
        time.sleep(3)

have = os.path.getsize(PART)
print(f"final size {have} (expected {TOTAL})", flush=True)
if have == TOTAL:
    os.replace(PART, DST)
    print("DOWNLOAD_COMPLETE", flush=True)
else:
    print("SIZE_MISMATCH", flush=True)
    sys.exit(1)
