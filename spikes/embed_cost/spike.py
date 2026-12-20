"""Spike: what does re-embedding the whole library cost? Measure the production passage model on CPU.

Samples real lines from seforim.db (random books, cleaned like the candidate recipe), tokenizes them
with the model's own tokenizer (cap = model.json max_tokens), and times the ONNX graph:
  - batch 1, as the device-side backend runs (one text per run, no padding);
  - length-sorted batches of 32 (how a server would run it; padding inside a sorted batch is small).
Reports texts/s and tokens/s. A GPU estimate is derived from tokens per text, not measured here.

usage: python spike.py <seforim.db> <model dir> [samples] [threads]
"""

import html
import random
import re
import sqlite3
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort
import zstandard  # pip: numpy onnxruntime zstandard "tokenizers<1"
from tokenizers import Tokenizer

db, model_dir = sys.argv[1], sys.argv[2]
SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
THREADS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
random.seed(3)

con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
dict_bytes = con.execute("SELECT dict FROM zstd_dict ORDER BY id LIMIT 1").fetchone()[0]
dctx = zstandard.ZstdDecompressor(dict_data=zstandard.ZstdCompressionDict(dict_bytes))
max_line = con.execute("SELECT max(id) FROM line").fetchone()[0]


def clean(t):
    t = re.sub(r"<[^>]+>", " ", t)
    t = unicodedata.normalize("NFKC", t)
    t = re.sub("[\u0591-\u05c7]", "", t)
    t = " ".join(t.split())
    return t.replace("״", '"').replace("׳", "'")


texts = []
while len(texts) < SAMPLES:
    lid = random.randint(1, max_line)
    row = con.execute("SELECT content FROM line_content WHERE id = ?", (lid,)).fetchone()
    if not row:
        continue
    blob = row[0]
    raw = dctx.decompress(blob).decode() if blob[:4] == b"\x28\xb5\x2f\xfd" else bytes(blob).decode()
    t = clean(raw)
    if len(t) >= 5:
        texts.append(t[:2000])

tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
max_tokens = 512


class Enc:
    def __init__(self, ids):
        # Cap at max_tokens, keeping the closing special token as truncation does.
        self.ids = ids if len(ids) <= max_tokens else ids[: max_tokens - 1] + ids[-1:]


enc = [Enc(tok.encode(t).ids) for t in texts]
lens = np.array([len(e.ids) for e in enc])

so = ort.SessionOptions()
so.intra_op_num_threads = THREADS
so.inter_op_num_threads = 1
sess = ort.InferenceSession(f"{model_dir}/model.onnx", so, providers=["CPUExecutionProvider"])
inputs = [i.name for i in sess.get_inputs()]


def feed(batch):
    n = max(len(e.ids) for e in batch)
    ids = np.zeros((len(batch), n), dtype=np.int64)
    mask = np.zeros((len(batch), n), dtype=np.int64)
    for r, e in enumerate(batch):
        ids[r, : len(e.ids)] = e.ids
        mask[r, : len(e.ids)] = 1
    f = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in inputs:
        f["token_type_ids"] = np.zeros_like(ids)
    return f


sess.run(None, feed(enc[:4]))  # warm-up
t = time.time()
for e in enc:
    sess.run(None, feed([e]))
b1 = time.time() - t

order = sorted(range(len(enc)), key=lambda i: lens[i])
t = time.time()
for s in range(0, len(order), 32):
    sess.run(None, feed([enc[i] for i in order[s : s + 32]]))
b32 = time.time() - t

print(f"samples={len(enc)} threads={THREADS} tokens_mean={lens.mean():.1f} tokens_p50={int(np.median(lens))} "
      f"tokens_p95={int(np.percentile(lens, 95))} capped_at_{max_tokens}={int((lens >= max_tokens).sum())}")
print(f"batch1 texts_per_s={len(enc) / b1:.1f} tokens_per_s={lens.sum() / b1:.0f}")
print(f"batch32_sorted texts_per_s={len(enc) / b32:.1f} tokens_per_s={lens.sum() / b32:.0f}")
print(f"inputs={inputs} model_file_mb={__import__('os').path.getsize(model_dir + '/model.onnx') / 2**20:.0f}")
