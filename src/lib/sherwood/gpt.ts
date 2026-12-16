import { mulberry32, sha256Hex, type DistItem, type Step } from "./engine";

export type NetManifest = {
  d: number;
  nLayer: number;
  nHead: number;
  dFf: number;
  seq: number;
  chars: string;
  tensors: { name: string; offset: number; n: number }[];
};

export type Net = {
  d: number;
  nLayer: number;
  nHead: number;
  dFf: number;
  seq: number;
  chars: string;
  stoi: Map<string, number>;
  w: Record<string, Float32Array>;
};

const EPS = 1e-5;

function float16(h: number) {
  const sign = (h & 0x8000) >> 15;
  const exp = (h & 0x7c00) >> 10;
  const frac = h & 0x03ff;
  if (exp === 0) return (sign ? -1 : 1) * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign ? -Infinity : Infinity;
  return (sign ? -1 : 1) * 2 ** (exp - 15) * (1 + frac / 1024);
}

function readF16(buf: Uint8Array, offset: number, n: number) {
  const view = new DataView(buf.buffer, buf.byteOffset + offset, n * 2);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = float16(view.getUint16(i * 2, true));
  return out;
}

export function netFrom(manifest: NetManifest, buf: Uint8Array): Net {
  const w: Record<string, Float32Array> = {};
  for (const tensor of manifest.tensors) w[tensor.name] = readF16(buf, tensor.offset, tensor.n);
  return {
    d: manifest.d,
    nLayer: manifest.nLayer,
    nHead: manifest.nHead,
    dFf: manifest.dFf,
    seq: manifest.seq,
    chars: manifest.chars,
    stoi: new Map([...manifest.chars].map((ch, i) => [ch, i])),
    w,
  };
}

function layerNorm(x: Float32Array, g: Float32Array, b: Float32Array) {
  let mean = 0;
  for (let i = 0; i < x.length; i++) mean += x[i];
  mean /= x.length;
  let varsum = 0;
  for (let i = 0; i < x.length; i++) {
    const d = x[i] - mean;
    varsum += d * d;
  }
  const inv = 1 / Math.sqrt(varsum / x.length + EPS);
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
  return y;
}

function gemv(w: Float32Array, x: Float32Array, rows: number, cols: number) {
  const y = new Float32Array(cols);
  for (let r = 0; r < rows; r++) {
    const a = x[r];
    const row = r * cols;
    for (let c = 0; c < cols; c++) y[c] += a * w[row + c];
  }
  return y;
}

function gelu(x: number) {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

export type Cache = { k: Float32Array[]; v: Float32Array[] }[];

export function emptyCache(net: Net): Cache {
  return Array.from({ length: net.nLayer }, () => ({ k: [], v: [] }));
}

export function pushToken(net: Net, cache: Cache, id: number, pos: number) {
  const d = net.d;
  const hd = d / net.nHead;
  let h = new Float32Array(d);
  const tok = net.w.tok;
  const posv = net.w.pos;
  for (let i = 0; i < d; i++) h[i] = tok[id * d + i] + posv[pos * d + i];
  for (let layer = 0; layer < net.nLayer; layer++) {
    const n1 = layerNorm(h, net.w[`ln1g${layer}`], net.w[`ln1b${layer}`]);
    const qkv = gemv(net.w[`wqkv${layer}`], n1, d, 3 * d);
    const q = qkv.subarray(0, d);
    const key = qkv.subarray(d, 2 * d);
    const val = qkv.subarray(2 * d, 3 * d);
    cache[layer].k.push(Float32Array.from(key));
    cache[layer].v.push(Float32Array.from(val));
    const keys = cache[layer].k;
    const vals = cache[layer].v;
    const ctx = new Float32Array(d);
    const scale = 1 / Math.sqrt(hd);
    for (let head = 0; head < net.nHead; head++) {
      const scores = new Float32Array(keys.length);
      let max = -Infinity;
      for (let t = 0; t < keys.length; t++) {
        let dot = 0;
        const kk = keys[t];
        for (let j = 0; j < hd; j++) dot += q[head * hd + j] * kk[head * hd + j];
        scores[t] = dot * scale;
        if (scores[t] > max) max = scores[t];
      }
      let sum = 0;
      for (let t = 0; t < scores.length; t++) {
        scores[t] = Math.exp(scores[t] - max);
        sum += scores[t];
      }
      for (let j = 0; j < hd; j++) {
        let acc = 0;
        for (let t = 0; t < scores.length; t++) acc += (scores[t] / sum) * vals[t][head * hd + j];
        ctx[head * hd + j] = acc;
      }
    }
    const ao = gemv(net.w[`wo${layer}`], ctx, d, d);
    const h1 = new Float32Array(d);
    for (let i = 0; i < d; i++) h1[i] = h[i] + ao[i];
    const n2 = layerNorm(h1, net.w[`ln2g${layer}`], net.w[`ln2b${layer}`]);
    const hid = gemv(net.w[`w1${layer}`], n2, d, net.dFf);
    for (let i = 0; i < hid.length; i++) hid[i] = gelu(hid[i]);
    const delta = gemv(net.w[`w2${layer}`], hid, net.dFf, d);
    h = new Float32Array(d);
    for (let i = 0; i < d; i++) h[i] = h1[i] + delta[i];
  }
  const nf = layerNorm(h, net.w.lng, net.w.lnb);
  const vocab = net.chars.length;
  const logits = new Float32Array(vocab);
  const table = net.w.tok;
  for (let v = 0; v < vocab; v++) {
    let dot = 0;
    const row = v * d;
    for (let i = 0; i < d; i++) dot += nf[i] * table[row + i];
    logits[v] = dot;
  }
  return logits;
}

function topFrom(logits: Float32Array, chars: string, temperature: number) {
  const t = Math.min(1.5, Math.max(0.2, temperature));
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp((logits[i] - max) / t);
    sum += exps[i];
  }
  const ranked = [...exps].map((p, i) => ({ token: chars[i] === "\n" ? "↵" : chars[i], p: p / sum, i }));
  ranked.sort((a, b) => b.p - a.p);
  return { exps, sum, top: ranked.slice(0, 6).map(({ token, p }) => ({ token, p })) as DistItem[] };
}

export async function hashBuffer(buf: ArrayBuffer) {
  return sha256Hex(buf);
}

export async function answerNet(
  net: Net,
  question: string,
  temperature: number,
  seed: number,
  onStep: (step: Step, text: string) => void,
) {
  const rng = mulberry32(seed);
  const ids: number[] = [];
  const prompt = `Q ${question.trim()}\nA `;
  for (const ch of prompt) {
    const id = net.stoi.get(ch);
    if (id !== undefined) ids.push(id);
  }
  const cache = emptyCache(net);
  let logits = new Float32Array(net.chars.length);
  const limit = Math.min(net.seq - 1, ids.length);
  for (let i = 0; i < limit; i++) logits = pushToken(net, cache, ids[i], i);
  let text = "";
  const room = net.seq - cache[0].k.length;
  for (let n = 0; n < Math.min(room, 180); n++) {
    if (text.length >= 2 && text[text.length - 1] === text[text.length - 2]) {
      const repeat = net.stoi.get(text[text.length - 1]);
      if (repeat !== undefined) logits[repeat] -= 3;
    }
    const { exps, sum, top } = topFrom(logits, net.chars, temperature);
    const roll = rng();
    let acc = 0;
    let pick = exps.length - 1;
    const target = roll * sum;
    for (let i = 0; i < exps.length; i++) {
      acc += exps[i];
      if (target <= acc) {
        pick = i;
        break;
      }
    }
    const ch = net.chars[pick];
    const step: Step = { token: ch === "\n" ? "↵" : ch, top, roll, locked: false };
    if (ch === "\n") {
      onStep(step, text);
      break;
    }
    text += ch;
    onStep(step, text);
    const pos = cache[0].k.length;
    if (pos >= net.seq) break;
    logits = pushToken(net, cache, pick, pos);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  return text.trim();
}
