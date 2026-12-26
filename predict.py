"""Run R461-A from raw UTF-8 JSON, separating the two Transformers environments."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np
import fusion

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
DAY = ROOT / "runs/r105/day321"
os.environ.setdefault("PUBLIC314_BLOCKS", "6")


def tokenize(docs, folder, limit):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    rows = [v.ids[:limit] for v in tok.encode_batch(docs, add_special_tokens=False)]
    sizes = np.asarray(list(map(len, rows)), dtype="i4")
    if sizes.min() < 2:
        raise ValueError("Every document must contain at least two tokens")
    return sizes, np.concatenate(rows).astype("i4"), np.r_[0, sizes.cumsum(dtype="i8")]


def text_reader(docs, tag):
    import torch
    import engine435 as q
    from safetensors.torch import load_file
    n, t, p = tokenize(docs, q.Q, q.CAP)
    net = q.network(tag).eval()
    weights = load_file(str(DAY / (tag + "_all.safetensors")))
    assert set(weights) == {k for k, v in net.named_parameters() if v.requires_grad}
    net.load_state_dict(weights, strict=False)
    data = (n, t, p)
    order = np.arange(len(n))
    if tag == "r435":
        return q.score(net, data, order).astype(float)
    scores = np.empty((len(n), 3), "f")
    with torch.inference_mode():
        for i in order:
            width = int((n[i] + 127) // 128) * 128
            scores[i:i+1] = net(*q.batch(data, order[i:i+1], width)).cpu().numpy()
    return scores.astype(float)


def language_reader(docs):
    import torch
    import r327 as m
    from safetensors import safe_open
    from safetensors.torch import load_file
    folder = ROOT / "models/r13/q3base"
    n, t, p = tokenize(docs, folder, 768)
    base = m.R.Base(folder)
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(folder / index["model.norm.weight"]), framework="pt", device="cpu") as f:
        base.last = f.get_tensor("model.norm.weight").cuda()
    net = m.lm_heads(6)
    net.load_state_dict(load_file(str(DAY / "r327_all.safetensors")), strict=True)

    class Documents:
        sz = n

        def batch(self, idx, width):
            z = np.full((len(idx), width), 151643, dtype="i8")
            for i, j in enumerate(idx):
                z[i, :n[j]] = t[p[j]:p[j+1]]
            return (torch.as_tensor(z, device="cuda"),
                    torch.as_tensor(n[idx], device="cuda", dtype=torch.long), None)

    return m.score_lm(base, net, Documents(), np.arange(len(n))).astype(float)


def masks(d):
    base, margin = d["out"].T
    cal = fusion.cfg["cal"]
    q = d["r435"].astype(float) @ np.asarray(cal["w"]) + cal["b"]
    hp = fusion.cfg["hp"]
    margin = margin + hp["a"] * np.clip(fusion.hr(q) - fusion.hr(d["old"]), -5, 5) + hp["t"]
    gate = (base != 0) & (np.abs(d["gate"].min(1)) <= 1.25001)
    need = (base != 1) & (np.abs(margin) <= 2.37501)
    return gate, need


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["reference", "direct", "gate", "lm", "finish"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("prediction.json"))
    args = parser.parse_args()
    raw = args.source.read_bytes()
    items = json.loads(raw.decode("utf-8-sig"))
    ids = [r["id"] for r in items]
    texts = [r["text"] for r in items]
    assert len(ids) == len(set(ids)) and all(isinstance(t, str) and t.strip() for t in texts)
    key = hashlib.sha256(raw + (ROOT / "config.json").read_bytes()).hexdigest()
    folder = args.cache / key
    folder.mkdir(exist_ok=True, parents=True)
    stage = args.stage
    if stage != "finish":
        import torch
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("high")
    if stage == "reference":
        from reference import legacy
        out, old, gate = legacy(texts)
        result = dict(out=out, old=old, gate=gate)
    elif stage == "direct":
        result = dict(r435=text_reader(texts, "r435"))
    else:
        d = {}
        for name in ["reference", "direct"] + (["gate", "lm"] if stage == "finish" else []):
            with np.load(folder / (name + ".npz"), allow_pickle=False) as saved:
                d.update(dict(saved))
        gate, need = masks(d)
        if stage == "gate":
            subset = [texts[i] for i in np.flatnonzero(gate)]
            result = dict(r346=text_reader(subset, "r346") if subset else np.empty((0, 3)))
        elif stage == "lm":
            subset = [texts[i] for i in np.flatnonzero(need)]
            result = dict(r327=language_reader(subset) if subset else np.empty((0, 60)))
        else:
            assert d["r346"].shape == (gate.sum(), 3) and d["r327"].shape == (need.sum(), 60)
            labels = fusion.predict(d)
            output = [dict(id=i, label=int(v)) for i, v in zip(ids, labels, strict=True)]
            assert [r["id"] for r in output] == ids and all(r["label"] in (0, 1, 2) for r in output)
            args.output.write_bytes(json.dumps(output, ensure_ascii=False, indent=2).encode("utf-8"))
            print("Wrote", len(output), "records to", args.output)
            return
    assert all(np.isfinite(x).all() for x in result.values())
    np.savez_compressed(folder / (stage + ".npz"), **result)
    print(stage, {k: v.shape for k, v in result.items()})


if __name__ == "__main__":
    main()
