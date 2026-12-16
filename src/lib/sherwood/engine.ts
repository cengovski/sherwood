import { pieces, type Piece } from "./manifest";

export type Weights = {
  version: number;
  uni: Record<string, number>;
  bi: Record<string, Record<string, number>>;
  tri: Record<string, Record<string, number>>;
};

export type DistItem = { token: string; p: number };

export type Step = {
  token: string;
  top: DistItem[];
  roll: number;
  locked: boolean;
};

export type Qa = { q: string; a: string };

export function tokenize(text: string): string[] {
  return text
    .toLocaleLowerCase("en")
    .replace(/([.?!,;:])/g, " $1 ")
    .split(/\s+/)
    .filter(Boolean);
}

export async function sha256Hex(buf: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function parseQa(text: string): Qa[] {
  const out: Qa[] = [];
  let q = "";
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line.startsWith("Q ")) q = line.slice(2).trim();
    else if (line.startsWith("A ") && q) {
      out.push({ q, a: line.slice(2).trim() });
      q = "";
    }
  }
  return out;
}

function score(question: string, user: string): number {
  const qTokens = new Set(tokenize(question).filter((t) => t.length > 2));
  if (!qTokens.size) return 0;
  const u = tokenize(user);
  let hit = 0;
  for (const t of u) if (qTokens.has(t)) hit += 1;
  const covered = hit / qTokens.size;
  const joinedQ = tokenize(question).join(" ");
  const joinedU = u.join(" ");
  if (joinedU.includes(joinedQ) || joinedQ.includes(joinedU)) return Math.max(covered, 0.92);
  return covered;
}

export function matchQa(user: string, pairs: Qa[]): Qa | null {
  let best: Qa | null = null;
  let bestScore = 0;
  for (const pair of pairs) {
    const s = score(pair.q, user);
    if (s > bestScore) {
      best = pair;
      bestScore = s;
    }
  }
  return best && bestScore >= 0.55 ? best : null;
}

function mixTable(
  table: Record<string, number> | undefined,
  scale: number,
  into: Map<string, number>,
) {
  if (!table) return false;
  let sum = 0;
  for (const v of Object.values(table)) sum += v;
  if (!sum) return false;
  for (const [k, v] of Object.entries(table)) {
    into.set(k, (into.get(k) ?? 0) + (v / sum) * scale);
  }
  return true;
}

export function distribution(w: Weights, a: string, b: string, temperature: number): DistItem[] {
  const into = new Map<string, number>();
  const hasTri = mixTable(w.tri[`${a}\t${b}`], 0.72, into);
  const hasBi = mixTable(w.bi[b], hasTri ? 0.2 : 0.82, into);
  mixTable(w.uni, hasTri ? 0.08 : hasBi ? 0.18 : 1, into);
  const t = Math.min(1.5, Math.max(0.2, temperature));
  const items = [...into.entries()].map(([token, p]) => ({
    token,
    p: Math.pow(Math.max(p, 1e-8), 1 / t),
  }));
  const z = items.reduce((s, i) => s + i.p, 0) || 1;
  return items
    .map((i) => ({ token: i.token, p: i.p / z }))
    .sort((x, y) => y.p - x.p);
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(items: DistItem[], roll: number): string {
  let acc = 0;
  for (const item of items) {
    acc += item.p;
    if (roll < acc) return item.token;
  }
  return items[items.length - 1]?.token ?? "</s>";
}

function stepFor(
  w: Weights,
  ctx: [string, string],
  temperature: number,
  rng: () => number,
  force?: string,
): Step {
  const top = distribution(w, ctx[0], ctx[1], temperature).slice(0, 6);
  const roll = rng();
  const token = force ?? pick(top.length ? distribution(w, ctx[0], ctx[1], temperature) : top, roll);
  return { token, top, roll, locked: force !== undefined };
}

export function planAnswer(
  w: Weights,
  user: string,
  locked: string | null,
  seed: number,
  temperature: number,
): Step[] {
  const rng = mulberry32(seed);
  const steps: Step[] = [];
  let ctx: [string, string] = ["<s>", "<s>"];
  if (locked) {
    const tokens = tokenize(locked);
    for (const token of tokens) {
      steps.push(stepFor(w, ctx, temperature, rng, token));
      ctx = [ctx[1], token];
    }
    return steps;
  }
  const primed = tokenize(user).filter((t) => w.uni[t]);
  if (primed.length >= 2) ctx = [primed[primed.length - 2], primed[primed.length - 1]];
  else if (primed.length === 1) ctx = ["<s>", primed[0]];
  for (let i = 0; i < 42; i++) {
    const step = stepFor(w, ctx, temperature, rng);
    if (step.token === "</s>" || step.token === "<s>") break;
    steps.push(step);
    ctx = [ctx[1], step.token];
    const tail = steps.map((s) => s.token).join(" ");
    if (i > 10 && /[.?!]$/.test(tail)) break;
  }
  return steps;
}

export function stepsToText(steps: Step[]): string {
  let out = "";
  for (const step of steps) {
    if (/^[.?!,;:]$/.test(step.token)) out += step.token;
    else out += (out ? " " : "") + step.token;
  }
  return out;
}

export function trainTexts(chunks: string[]): Weights {
  const uni = new Map<string, number>();
  const bi = new Map<string, Map<string, number>>();
  const tri = new Map<string, Map<string, number>>();
  const bump = (map: Map<string, number>, key: string) => map.set(key, (map.get(key) ?? 0) + 1);
  const bump2 = (map: Map<string, Map<string, number>>, a: string, b: string) => {
    let inner = map.get(a);
    if (!inner) {
      inner = new Map();
      map.set(a, inner);
    }
    bump(inner, b);
  };
  for (const chunk of chunks) {
    const blocks = chunk
      .split(/\n\s*\n/)
      .map((block) => block.trim())
      .filter(Boolean);
    for (const block of blocks) {
      const body = block
        .split("\n")
        .map((line) => line.replace(/^(Q|A)\s+/, ""))
        .join(" ");
      const seq = ["<s>", "<s>", ...tokenize(body), "</s>"];
      for (let i = 0; i < seq.length; i++) {
        bump(uni, seq[i]);
        if (i >= 1) bump2(bi, seq[i - 1], seq[i]);
        if (i >= 2) bump2(tri, `${seq[i - 2]}\t${seq[i - 1]}`, seq[i]);
      }
    }
  }
  const obj = (map: Map<string, number>) =>
    Object.fromEntries([...map.entries()].sort(([a], [b]) => a.localeCompare(b, "tr")));
  const nest = (map: Map<string, Map<string, number>>) => {
    const out: Record<string, Record<string, number>> = {};
    for (const key of [...map.keys()].sort((a, b) => a.localeCompare(b, "tr"))) {
      out[key] = obj(map.get(key)!);
    }
    return out;
  };
  return { version: 1, uni: obj(uni), bi: nest(bi), tri: nest(tri) };
}

export async function fetchPiece(piece: Piece): Promise<{ text: string; ok: boolean }> {
  const res = await fetch(piece.file);
  if (!res.ok) throw new Error(`${piece.name} alınamadı`);
  const buf = await res.arrayBuffer();
  const hex = await sha256Hex(buf);
  const text = new TextDecoder().decode(buf);
  return { text, ok: hex === piece.sha256 };
}

export { pieces };
