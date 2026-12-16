#!/usr/bin/env python3
"""Train a small Sherwood transformer on the local canon and split the weights."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "public" / "sherwood" / "canon"
SPEC = ROOT / "public" / "sherwood" / "spec.txt"
OUT = ROOT / "public" / "sherwood" / "net"
MANIFEST_TS = ROOT / "src" / "lib" / "sherwood" / "manifest.ts"

D = 160
N_LAYER = 4
N_HEAD = 4
D_FF = 640
SEQ = 160
HD = D // N_HEAD
EPS = 1e-5
CHUNK = 96 * 1024


def load_docs():
    docs = []
    for path in sorted(CANON.glob("*.txt")):
        if path.name == "09-questions.txt":
            q = ""
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if line.startswith("Q "):
                    q = line
                elif line.startswith("A ") and q:
                    docs.append(q + "\n" + line)
                    q = ""
            continue
        text = path.read_text(encoding="utf-8").strip()
        for block in text.split("\n\n"):
            block = " ".join(block.split())
            if block:
                docs.append(block)
    docs.append(SPEC.read_text(encoding="utf-8").strip())
    questions = [doc for doc in docs if doc.startswith("Q ")]
    docs.extend(questions * 3)
    return docs


def build_vocab(docs):
    chars = sorted(set("".join(docs)))
    stoi = {c: i for i, c in enumerate(chars)}
    return chars, stoi


def windows(docs, stoi):
    ids = []
    for doc in docs:
        ids.extend(stoi[c] for c in doc)
        ids.append(stoi["\n"])
    ids = np.asarray(ids, dtype=np.int32)
    xs, ys = [], []
    for i in range(SEQ, len(ids), 8):
        xs.append(ids[i - SEQ : i])
        ys.append(ids[i - SEQ + 1 : i + 1])
    return np.stack(xs), np.stack(ys)


def init(v):
    rng = np.random.default_rng(7)
    p = {}
    p["tok"] = rng.normal(0, 0.02, (v, D)).astype(np.float32)
    p["pos"] = rng.normal(0, 0.02, (SEQ, D)).astype(np.float32)
    for i in range(N_LAYER):
        p[f"ln1g{i}"] = np.ones(D, np.float32)
        p[f"ln1b{i}"] = np.zeros(D, np.float32)
        p[f"wqkv{i}"] = rng.normal(0, 0.02, (D, 3 * D)).astype(np.float32)
        p[f"wo{i}"] = rng.normal(0, 0.02, (D, D)).astype(np.float32)
        p[f"ln2g{i}"] = np.ones(D, np.float32)
        p[f"ln2b{i}"] = np.zeros(D, np.float32)
        p[f"w1{i}"] = rng.normal(0, 0.02, (D, D_FF)).astype(np.float32)
        p[f"w2{i}"] = rng.normal(0, 0.02, (D_FF, D)).astype(np.float32)
    p["lng"] = np.ones(D, np.float32)
    p["lnb"] = np.zeros(D, np.float32)
    return p


def softmax(x):
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def gelu_grad(x):
    # d gelu / dx
    u = np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * x**2)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t**2) * du


def layer_norm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + EPS)
    y = (x - mu) * inv
    return y * g + b, y, inv


def layer_norm_back(dout, y, inv, g):
    d = y.shape[-1]
    dy = dout * g
    dvar = (dy * y * (-0.5) * inv).sum(-1, keepdims=True)
    dx = dy * inv + (y * dvar * 2 / d)  # incomplete, use standard formula
    # Karpathy formula:
    # dx = (1/n) * inv * (n*dy - dy.sum - y * (dy*y).sum)
    n = d
    dy_sum = dy.sum(-1, keepdims=True)
    ydy_sum = (dy * y).sum(-1, keepdims=True)
    dx = inv * (dy - dy_sum / n - y * ydy_sum / n)
    dg = (dout * y).sum(axis=tuple(range(dout.ndim - 1)))
    db = dout.sum(axis=tuple(range(dout.ndim - 1)))
    return dx.astype(np.float32), dg.astype(np.float32), db.astype(np.float32)


def forward_loss(p, x, y):
    b, t = x.shape
    h = p["tok"][x] + p["pos"][:t]
    cache = []
    for i in range(N_LAYER):
        n1, y1, inv1 = layer_norm(h, p[f"ln1g{i}"], p[f"ln1b{i}"])
        qkv = n1 @ p[f"wqkv{i}"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(HD)
        mask = np.tril(np.ones((t, t), np.float32))
        scores = np.where(mask == 1, scores, -1e9)
        att = softmax(scores)
        ctx = att @ v
        ctx = ctx.transpose(0, 2, 1, 3).reshape(b, t, D)
        ao = ctx @ p[f"wo{i}"]
        h1 = h + ao
        n2, y2, inv2 = layer_norm(h1, p[f"ln2g{i}"], p[f"ln2b{i}"])
        hid = n2 @ p[f"w1{i}"]
        act = gelu(hid)
        delta = act @ p[f"w2{i}"]
        h = h1 + delta
        cache.append((n1, y1, inv1, q, k, v, att, ctx, ao, h1, n2, y2, inv2, hid, act, delta))
    nf, yf, invf = layer_norm(h, p["lng"], p["lnb"])
    logits = nf @ p["tok"].T
    logp = logits - logits.max(-1, keepdims=True)
    exp = np.exp(logp)
    prob = exp / exp.sum(-1, keepdims=True)
    n = y.size
    loss = -np.log(prob[np.arange(b)[:, None], np.arange(t), y] + 1e-12).mean()
    dlogits = prob
    dlogits[np.arange(b)[:, None], np.arange(t), y] -= 1
    dlogits /= n
    grads = {k: np.zeros_like(v) for k, v in p.items()}
    dnf = dlogits @ p["tok"]
    grads["tok"] += dlogits.reshape(-1, p["tok"].shape[0]).T @ nf.reshape(-1, D)
    dh, dg, db = layer_norm_back(dnf, yf, invf, p["lng"])
    grads["lng"] += dg
    grads["lnb"] += db
    for i in range(N_LAYER - 1, -1, -1):
        n1, y1, inv1, q, k, v, att, ctx, ao, h1, n2, y2, inv2, hid, act, delta = cache[i]
        ddelta = dh
        dh1 = dh
        grads[f"w2{i}"] += act.reshape(-1, D_FF).T @ ddelta.reshape(-1, D)
        dact = ddelta @ p[f"w2{i}"].T
        dhid = dact * gelu_grad(hid)
        grads[f"w1{i}"] += n2.reshape(-1, D).T @ dhid.reshape(-1, D_FF)
        dn2 = dhid @ p[f"w1{i}"].T
        dh1 = dh1 + layer_norm_back(dn2, y2, inv2, p[f"ln2g{i}"])[0]
        dg2, db2 = layer_norm_back(dn2, y2, inv2, p[f"ln2g{i}"])[1:]
        grads[f"ln2g{i}"] += dg2
        grads[f"ln2b{i}"] += db2
        dao = dh1
        dh = dh1
        grads[f"wo{i}"] += ctx.reshape(-1, D).T @ dao.reshape(-1, D)
        dctx = (dao @ p[f"wo{i}"].T).reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        datt = dctx @ v.transpose(0, 1, 3, 2)
        dv = att.transpose(0, 1, 3, 2) @ dctx
        dscore = att * (datt - (datt * att).sum(-1, keepdims=True))
        dscore = dscore / np.sqrt(HD)
        dq = dscore @ k
        dk = dscore.transpose(0, 1, 3, 2) @ q
        def join(tns):
            return tns.transpose(0, 2, 1, 3).reshape(b, t, D)
        dqkv = np.concatenate([join(dq), join(dk), join(dv)], axis=-1)
        grads[f"wqkv{i}"] += n1.reshape(-1, D).T @ dqkv.reshape(-1, 3 * D)
        dn1 = dqkv @ p[f"wqkv{i}"].T
        dx, dg1, db1 = layer_norm_back(dn1, y1, inv1, p[f"ln1g{i}"])
        grads[f"ln1g{i}"] += dg1
        grads[f"ln1b{i}"] += db1
        dh = dh + dx
    grads["pos"] += dh.sum(0)
    np.add.at(grads["tok"], x.reshape(-1), dh.reshape(-1, D))
    return float(loss), grads


def adam_step(p, m, v, g, step, lr):
    b1, b2, eps = 0.9, 0.95, 1e-8
    for k in p:
        m[k] = b1 * m[k] + (1 - b1) * g[k]
        v[k] = b2 * v[k] + (1 - b2) * (g[k] * g[k])
        mh = m[k] / (1 - b1**step)
        vh = v[k] / (1 - b2**step)
        p[k] -= lr * mh / (np.sqrt(vh) + eps)


def train(p, xs, ys):
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    rng = np.random.default_rng(1)
    bs = 16
    lr = 3e-3
    step = 0
    for epoch in range(1, 9):
        perm = rng.permutation(len(xs))
        total = 0.0
        seen = 0
        for start in range(0, len(xs), bs):
            step += 1
            pick = perm[start : start + bs]
            loss, grads = forward_loss(p, xs[pick], ys[pick])
            gnorm = float(np.sqrt(sum(np.square(g).sum() for g in grads.values())))
            if gnorm > 8:
                grads = {k: g * (8 / gnorm) for k, g in grads.items()}
            adam_step(p, m, v, grads, step, lr)
            total += loss
            seen += 1
        print(f"epoch {epoch} loss {total / seen:.4f}", flush=True)
    return p


def pack(p, chars):
    order = ["tok", "pos"]
    for i in range(N_LAYER):
        order += [f"ln1g{i}", f"ln1b{i}", f"wqkv{i}", f"wo{i}", f"ln2g{i}", f"ln2b{i}", f"w1{i}", f"w2{i}"]
    order += ["lng", "lnb"]
    blobs = []
    tensors = []
    offset = 0
    for name in order:
        raw = np.ascontiguousarray(p[name].astype(np.float16)).tobytes()
        tensors.append({"name": name, "offset": offset, "n": int(p[name].size)})
        blobs.append(raw)
        offset += len(raw)
    blob = b"".join(blobs)
    OUT.mkdir(parents=True, exist_ok=True)
    pieces = []
    for i in range(0, len(blob), CHUNK):
        part = blob[i : i + CHUNK]
        name = f"w{i // CHUNK:02d}.bin"
        (OUT / name).write_bytes(part)
        digest = hashlib.sha256(part).hexdigest()
        pieces.append({"file": f"/sherwood/net/{name}", "bytes": len(part), "sha256": digest})
    meta = {
        "d": D,
        "nLayer": N_LAYER,
        "nHead": N_HEAD,
        "dFf": D_FF,
        "seq": SEQ,
        "chars": "".join(chars),
        "params": int(sum(v.size for v in p.values())),
        "tensors": tensors,
        "pieces": pieces,
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta, len(blob)


def write_ts():
    files = []

    def add(pid, group, name, path: Path, url):
        data = path.read_bytes()
        files.append(
            {
                "id": pid,
                "group": group,
                "name": name,
                "file": url,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    meta = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    for i, piece in enumerate(meta["pieces"]):
        add(f"w{i:02d}", "model", f"weights {i + 1:02d}", ROOT / "public" / piece["file"].lstrip("/"), piece["file"])
    add("manifest", "kod", "manifest", OUT / "manifest.json", "/sherwood/net/manifest.json")
    add("spec", "kod", "spec", SPEC, "/sherwood/spec.txt")
    for path in sorted(CANON.glob("*.txt")):
        add(path.stem, "kanon", path.stem.split("-", 1)[1], path, f"/sherwood/canon/{path.name}")
    body = json.dumps(files, ensure_ascii=False, indent=2)
    MANIFEST_TS.write_text(
        "export type PieceGroup = \"model\" | \"kanon\" | \"kod\";\n\n"
        "export type Piece = {\n"
        "  id: string;\n"
        "  group: PieceGroup;\n"
        "  name: string;\n"
        "  file: string;\n"
        "  bytes: number;\n"
        "  sha256: string;\n"
        "};\n\n"
        f"export const pieces: Piece[] = {body};\n",
        encoding="utf-8",
    )


def recall(p, chars, stoi):
    itos = {i: c for c, i in stoi.items()}
    prompts = ["Q What is Sherwood\nA ", "Q What are the colors\nA ", "Q Does my text leave\nA "]
    for prompt in prompts:
        ids = [stoi.get(c, stoi[" "]) for c in prompt][-SEQ:]
        out = []
        for _ in range(180):
            x = np.zeros((1, SEQ), np.int32)
            seq = ids[-SEQ:]
            x[0, -len(seq) :] = seq
            # use a one-position forward by calling loss path's logits via a short function
            text = step_logits(p, np.asarray(seq, np.int32))
            # greedy
            nxt = int(text.argmax())
            ch = itos[nxt]
            if ch == "\n":
                break
            out.append(ch)
            ids.append(nxt)
        print(prompt.replace("\n", " | "), "=>", "".join(out), flush=True)


def step_logits(p, ids):
    t = len(ids)
    x = ids.reshape(1, t)
    h = p["tok"][x] + p["pos"][:t]
    b = 1
    for i in range(N_LAYER):
        n1, _, _ = layer_norm(h, p[f"ln1g{i}"], p[f"ln1b{i}"])
        qkv = n1 @ p[f"wqkv{i}"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, N_HEAD, HD).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(HD)
        mask = np.tril(np.ones((t, t), np.float32))
        scores = np.where(mask == 1, scores, -1e9)
        att = softmax(scores)
        ctx = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, D)
        h = h + ctx @ p[f"wo{i}"]
        n2, _, _ = layer_norm(h, p[f"ln2g{i}"], p[f"ln2b{i}"])
        h = h + gelu(n2 @ p[f"w1{i}"]) @ p[f"w2{i}"]
    nf, _, _ = layer_norm(h, p["lng"], p["lnb"])
    return nf[0, -1] @ p["tok"].T


def load_packed():
    meta = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    blob = b"".join((ROOT / "public" / piece["file"].lstrip("/")).read_bytes() for piece in meta["pieces"])
    chars = list(meta["chars"])
    arrays = {}
    for tensor in meta["tensors"]:
        raw = blob[tensor["offset"] : tensor["offset"] + tensor["n"] * 2]
        arrays[tensor["name"]] = np.frombuffer(raw, dtype=np.float16).astype(np.float32).copy()
    v = len(chars)
    shapes = {"tok": (v, D), "pos": (SEQ, D), "lng": (D,), "lnb": (D,)}
    for i in range(N_LAYER):
        shapes[f"ln1g{i}"] = (D,)
        shapes[f"ln1b{i}"] = (D,)
        shapes[f"wqkv{i}"] = (D, 3 * D)
        shapes[f"wo{i}"] = (D, D)
        shapes[f"ln2g{i}"] = (D,)
        shapes[f"ln2b{i}"] = (D,)
        shapes[f"w1{i}"] = (D, D_FF)
        shapes[f"w2{i}"] = (D_FF, D)
    p = {name: arrays[name].reshape(shapes[name]) for name in shapes}
    return p, chars


def main():
    resume = "--resume" in sys.argv
    docs = load_docs()
    chars, stoi = build_vocab(docs)
    xs, ys = windows(docs, stoi)
    print(f"vocab {len(chars)} windows {len(xs)}", flush=True)
    if resume:
        p, saved = load_packed()
        if saved != chars:
            raise SystemExit("vocab değişti, devam edilemez")
        print("resume", flush=True)
    else:
        p = init(len(chars))
    print("params", sum(v.size for v in p.values()), flush=True)
    train(p, xs, ys)
    meta, nbytes = pack(p, chars)
    print(f"bytes {nbytes} pieces {len(meta['pieces'])}", flush=True)
    recall(p, chars, stoi)
    ids = [stoi[c] for c in "Q What is Sherwood\nA "]
    logits = step_logits(p, np.asarray(ids, np.int32))
    (OUT / "fixture.json").write_text(
        json.dumps({"ids": ids, "top": int(logits.argmax()), "logit0": [round(float(x), 5) for x in logits[:12]]}),
        encoding="utf-8",
    )
    write_ts()
    print("manifest", MANIFEST_TS, flush=True)


if __name__ == "__main__":
    main()
