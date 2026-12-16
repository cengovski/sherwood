#!/usr/bin/env python3
"""Train the 15M Sherwood transformer and pack float16 weights for chain upload."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "public" / "sherwood" / "canon"
SPEC = ROOT / "public" / "sherwood" / "spec.txt"
OUT = ROOT / "artifacts" / "sherwood15"

D = 384
N_LAYER = 8
N_HEAD = 8
D_FF = 1664
SEQ = 128
HD = D // N_HEAD
STEPS = 700
BATCH = 24


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.wqkv = nn.Linear(D, 3 * D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.ln2 = nn.LayerNorm(D)
        self.w1 = nn.Linear(D, D_FF, bias=False)
        self.w2 = nn.Linear(D_FF, D, bias=False)

    def forward(self, h):
        n1 = self.ln1(h)
        q, k, v = self.wqkv(n1).chunk(3, dim=-1)
        b, t, _ = q.shape
        q = q.view(b, t, N_HEAD, HD).transpose(1, 2)
        k = k.view(b, t, N_HEAD, HD).transpose(1, 2)
        v = v.view(b, t, N_HEAD, HD).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ctx = att.transpose(1, 2).contiguous().view(b, t, D)
        h = h + self.wo(ctx)
        h = h + self.w2(F.gelu(self.w1(self.ln2(h)), approximate="tanh"))
        return h


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tok = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(SEQ, D)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln = nn.LayerNorm(D)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x):
        b, t = x.shape
        h = self.tok(x) + self.pos(torch.arange(t, device=x.device))
        for block in self.blocks:
            h = block(h)
        return self.ln(h) @ self.tok.weight.T


def docs():
    chunks = []
    for path in sorted(CANON.glob("*.txt")):
        chunks.append(path.read_text(encoding="utf-8").strip())
    chunks.append(SPEC.read_text(encoding="utf-8").strip())
    return chunks


def pairs(text):
    q = ""
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Q "):
            q = line
        elif line.startswith("A ") and q:
            out.append(q + "\n" + line + "\n")
            q = ""
    return out


def main():
    torch.set_num_threads(2)
    text = "\n".join(docs())
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    qa = []
    for chunk in docs():
        qa.extend(pairs(chunk))
    prose = [block.strip() for block in text.split("\n\n") if block.strip() and not block.strip().startswith("Q ")]
    samples = qa * 6 + prose
    print(f"vocab {len(chars)} qa {len(qa)} samples {len(samples)}", flush=True)
    model = Model(len(chars))
    nparam = sum(p.numel() for p in model.parameters())
    print("params", nparam, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    rng = np.random.default_rng(7)
    for step in range(1, STEPS + 1):
        pick = rng.choice(len(samples), size=BATCH)
        batch = []
        for i in pick:
            ids = [stoi[c] for c in samples[int(i)]][:SEQ]
            batch.append(ids)
        width = max(len(row) for row in batch)
        x = torch.zeros(BATCH, width - 1, dtype=torch.long)
        y = torch.zeros(BATCH, width - 1, dtype=torch.long)
        mask = torch.zeros(BATCH, width - 1)
        for i, row in enumerate(batch):
            if len(row) < 2:
                continue
            n = len(row) - 1
            x[i, :n] = torch.tensor(row[:-1])
            y[i, :n] = torch.tensor(row[1:])
            mask[i, :n] = 1
        logits = model(x)
        loss = F.cross_entropy(logits[mask.bool()], y[mask.bool()])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
    pack(model, chars, stoi)
    recall(model, chars, stoi)


def pack(model, chars, stoi):
    model.eval()
    arrays = {}
    with torch.no_grad():
        arrays["tok"] = model.tok.weight.detach().cpu().numpy()
        arrays["pos"] = model.pos.weight.detach().cpu().numpy()
        arrays["lng"] = model.ln.weight.detach().cpu().numpy()
        arrays["lnb"] = model.ln.bias.detach().cpu().numpy()
        for i, block in enumerate(model.blocks):
            arrays[f"ln1g{i}"] = block.ln1.weight.detach().cpu().numpy()
            arrays[f"ln1b{i}"] = block.ln1.bias.detach().cpu().numpy()
            arrays[f"wqkv{i}"] = block.wqkv.weight.detach().cpu().numpy().T
            arrays[f"wo{i}"] = block.wo.weight.detach().cpu().numpy().T
            arrays[f"ln2g{i}"] = block.ln2.weight.detach().cpu().numpy()
            arrays[f"ln2b{i}"] = block.ln2.bias.detach().cpu().numpy()
            arrays[f"w1{i}"] = block.w1.weight.detach().cpu().numpy().T
            arrays[f"w2{i}"] = block.w2.weight.detach().cpu().numpy().T
    order = ["tok", "pos"]
    for i in range(N_LAYER):
        order += [f"ln1g{i}", f"ln1b{i}", f"wqkv{i}", f"wo{i}", f"ln2g{i}", f"ln2b{i}", f"w1{i}", f"w2{i}"]
    order += ["lng", "lnb"]
    blobs = []
    tensors = []
    offset = 0
    for name in order:
        raw = np.ascontiguousarray(arrays[name].astype(np.float16)).tobytes()
        tensors.append({"name": name, "offset": offset, "n": int(arrays[name].size)})
        blobs.append(raw)
        offset += len(raw)
    blob = b"".join(blobs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights.bin").write_bytes(blob)
    meta = {
        "d": D,
        "nLayer": N_LAYER,
        "nHead": N_HEAD,
        "dFf": D_FF,
        "seq": SEQ,
        "chars": "".join(chars),
        "params": int(sum(v.size for v in arrays.values())),
        "tensors": tensors,
    }
    (OUT / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    (OUT / "questions.txt").write_text((CANON / "09-questions.txt").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"packed {len(blob)} bytes params {meta['params']}", flush=True)


@torch.no_grad()
def recall(model, chars, stoi):
    model.eval()
    itos = {i: c for c, i in stoi.items()}
    prompts = [
        "Q What chain is this\nA ",
        "Q What is the Gold APY\nA ",
        "Q What is block.number\nA ",
        "Q Is this financial advice\nA ",
    ]
    for prompt in prompts:
        ids = [stoi.get(c, stoi.get(" ", 0)) for c in prompt]
        out = []
        for _ in range(160):
            x = torch.tensor(ids[-SEQ:], dtype=torch.long)[None, :]
            nxt = int(model(x)[0, -1].argmax())
            ch = itos[nxt]
            if ch == "\n":
                break
            out.append(ch)
            ids.append(nxt)
        print(prompt.split("\n")[0], "=>", "".join(out), flush=True)


if __name__ == "__main__":
    main()
