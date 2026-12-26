import os, sys, math, time, json, re, gc, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
log = print
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"

WEIGHTS = {
    "r145": "5f19a1442114d0ae543238e7b09de0fe675a2c38a38c33004e9ccd5b4b2c3257",
    "r146": "a7b2add253dc088703107194348343ee4e3333ac913036cfb54eb6db1144d616",
    "r177": "34bafcd610bfe6c8034e9ff257ed2ba5a3e372ec7ef0590a5bfb76b06b74bf03",
}

def marks(texts):
    # The training-only R16-all punctuation support combined with R17's regex.
    return np.array([bool(re.search(r"[#]|[.?!]{2,}",t)) or t.count("*")>=2 or t.count("_")>=2
                     for t in texts], dtype=bool)
