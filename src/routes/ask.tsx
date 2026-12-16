import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { Topbar } from "@/components/topbar";
import { INDEX_MAGIC, PUBLISHED_PACK, WEIGHT_MAGIC, decodePack, hexToBytes, hexToUtf8 } from "@/lib/sherwood/chain";
import {
  matchQa,
  parseQa,
  planAnswer,
  sha256Hex,
  pieces,
  stepsToText,
  type Qa,
  type Step,
  type Weights,
} from "@/lib/sherwood/engine";
import { answerNet, netFrom, type Net, type NetManifest } from "@/lib/sherwood/gpt";

export const Route = createFileRoute("/ask")({
  validateSearch: (search: Record<string, unknown>) => ({
    pack: typeof search.pack === "string" && /^0x[0-9a-fA-F]{64}$/.test(search.pack) ? search.pack : "",
  }),
  component: Ask,
});

type Check = "wait" | "ok" | "bad";

type Msg = { role: "user" | "model"; text: string; locked?: boolean };

const prompts = ["What is Sherwood", "What are the colors", "Does my text leave", "What chain is this"];

function present(text: string) {
  if (!text) return "";
  const head = text.charAt(0).toLocaleUpperCase("en");
  return head + text.slice(1);
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function Ask() {
  const { pack } = Route.useSearch();
  const [phase, setPhase] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [checks, setChecks] = useState<Record<string, Check>>({});
  const [error, setError] = useState("");
  const [weights, setWeights] = useState<Weights | null>(null);
  const [net, setNet] = useState<Net | null>(null);
  const [qa, setQa] = useState<Qa[]>([]);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [draft, setDraft] = useState("");
  const [temperature, setTemperature] = useState(0.25);
  const [seed, setSeed] = useState(42);
  const [busy, setBusy] = useState(false);
  const [last, setLast] = useState<Step | null>(null);

  async function load() {
    if (pack) {
      await loadChain(pack);
      return;
    }
    setPhase("loading");
    setError("");
    setChecks(Object.fromEntries(pieces.map((p) => [p.id, "wait"])));
    try {
      const parts: Uint8Array[] = [];
      let manifest: NetManifest | null = null;
      let qaText = "";
      for (const piece of pieces) {
        const res = await fetch(piece.file);
        if (!res.ok) throw new Error(`${piece.name} could not be fetched`);
        const buf = await res.arrayBuffer();
        const hex = await sha256Hex(buf);
        const ok = hex === piece.sha256;
        setChecks((prev) => ({ ...prev, [piece.id]: ok ? "ok" : "bad" }));
        if (!ok) throw new Error(`${piece.name} digest does not match`);
        if (piece.group === "model") parts.push(new Uint8Array(buf));
        const text = new TextDecoder().decode(buf);
        if (piece.id === "manifest") manifest = JSON.parse(text) as NetManifest;
        if (piece.id === "09-questions") qaText = text;
        await sleep(16);
      }
      if (!manifest) throw new Error("Spec file missing");
      const size = parts.reduce((sum, part) => sum + part.length, 0);
      const blob = new Uint8Array(size);
      let offset = 0;
      for (const part of parts) {
        blob.set(part, offset);
        offset += part.length;
      }
      setNet(netFrom(manifest, blob));
      setQa(parseQa(qaText));
      setPhase("ready");
    } catch {
      await loadChain(PUBLISHED_PACK);
    }
  }

  async function loadIndex(raw: Uint8Array) {
    const index = JSON.parse(new TextDecoder().decode(raw.slice(INDEX_MAGIC.length))) as {
      v: number;
      manifest: NetManifest;
      questions: string;
      pieces: { id: string; tx: string; sha256: string }[];
    };
    if (index.v !== 1 || !index.manifest || !Array.isArray(index.pieces)) {
      throw new Error("This transaction is not a weight index");
    }
    const parts: Uint8Array[] = [];
    for (const item of index.pieces) {
      setChecks((prev) => ({ ...prev, [item.id]: "wait" }));
      const res = await fetch(`/api/rh?op=tx&hash=${item.tx}`);
      const body = (await res.json()) as { input?: string; error?: string };
      if (!res.ok || !body.input) throw new Error(body.error ?? `${item.id} could not be read`);
      const bytes = hexToBytes(body.input);
      const magic = new TextDecoder().decode(bytes.slice(0, WEIGHT_MAGIC.length));
      if (magic !== WEIGHT_MAGIC) throw new Error(`${item.id} is not a weight piece`);
      const payload = bytes.slice(WEIGHT_MAGIC.length);
      const digest = await sha256Hex(payload.buffer);
      const ok = digest === item.sha256;
      setChecks((prev) => ({ ...prev, [item.id]: ok ? "ok" : "bad" }));
      if (!ok) throw new Error(`${item.id} digest does not match`);
      parts.push(payload);
    }
    const size = parts.reduce((sum, part) => sum + part.length, 0);
    const blob = new Uint8Array(size);
    let offset = 0;
    for (const part of parts) {
      blob.set(part, offset);
      offset += part.length;
    }
    setNet(netFrom(index.manifest, blob));
    setQa(parseQa(index.questions ?? ""));
    setPhase("ready");
  }

  async function loadChain(hash: string) {
    setPhase("loading");
    setError("");
    setChecks({ pack: "wait" });
    try {
      const res = await fetch(`/api/rh?op=tx&hash=${hash}`);
      const body = (await res.json()) as { input?: string; error?: string };
      if (!res.ok || !body.input) throw new Error(body.error ?? "pack could not be read");
      const bytes = hexToBytes(body.input);
      const magic = new TextDecoder().decode(bytes.slice(0, INDEX_MAGIC.length));
      if (magic === INDEX_MAGIC) {
        await loadIndex(bytes);
        return;
      }
      const decoded = decodePack(hexToUtf8(body.input));
      setWeights(JSON.parse(decoded.files.weights) as Weights);
      setQa(parseQa(decoded.files["09-questions"] ?? ""));
      setChecks({ pack: "ok" });
      setPhase("ready");
    } catch (err) {
      setChecks({ pack: "bad" });
      setPhase("error");
      setError(err instanceof Error ? err.message : "Chain pack did not open");
    }
  }

  useEffect(() => {
    if (pack) void loadChain(pack);
  }, [pack]);

  async function ask(text: string) {
    const q = text.trim();
    if (!q || busy || (!net && !weights)) return;
    setDraft("");
    setBusy(true);
    if (net) {
      setMsgs((prev) => [...prev, { role: "user", text: q }, { role: "model", text: "" }]);
      const written = await answerNet(net, q, temperature, seed, (step, shown) => {
        setLast(step);
        setMsgs((prev) => {
          const copy = prev.slice();
          copy[copy.length - 1] = { role: "model", text: present(shown), locked: false };
          return copy;
        });
      });
      if (!written) {
        setMsgs((prev) => {
          const copy = prev.slice();
          copy[copy.length - 1] = { role: "model", text: "The model stayed quiet.", locked: false };
          return copy;
        });
      }
      setBusy(false);
      return;
    }
    if (!weights) {
      setBusy(false);
      return;
    }
    const hit = matchQa(q, qa);
    const steps = planAnswer(weights, q, hit?.a ?? null, seed, temperature);
    setMsgs((prev) => [...prev, { role: "user", text: q }, { role: "model", text: "", locked: Boolean(hit) }]);
    let shown = "";
    for (const step of steps) {
      shown = stepsToText(steps.slice(0, steps.indexOf(step) + 1));
      const next = present(shown);
      setLast(step);
      setMsgs((prev) => {
        const copy = prev.slice();
        copy[copy.length - 1] = { role: "model", text: next, locked: Boolean(hit) };
        return copy;
      });
      await sleep(18);
    }
    if (!shown) {
      setMsgs((prev) => {
        const copy = prev.slice();
        copy[copy.length - 1] = { role: "model", text: "The model stayed quiet.", locked: false };
        return copy;
      });
    }
    setBusy(false);
  }

  return (
    <div className="min-h-dvh">
      <Topbar />
      <main className="mx-auto grid max-w-5xl gap-6 px-4 py-8 lg:grid-cols-[1fr_18rem]">
        <section>
          <p className="text-xs tracking-[0.22em] text-neon">ASK · NOTHING LEAVES</p>
          <h1 className="mt-2 font-display text-4xl text-ink">Ask Sherwood</h1>
          {phase !== "ready" ? (
            <div className="mt-6 border border-line bg-bark p-4">
              <p className="text-sm leading-relaxed text-stone">
                {pack
                  ? "Each weight piece is read from its own Robinhood Chain transaction, then SHA-256 is checked. A text pack still opens the older canon."
                  : "Weight pieces download, SHA-256 is checked, then the transformer opens."}
              </p>
              <button
                type="button"
                onClick={load}
                disabled={phase === "loading"}
                className="mt-4 rounded-full bg-neon px-5 py-3 text-sm font-medium text-night disabled:opacity-50"
              >
                {phase === "loading" ? "Checking" : "Load model"}
              </button>
              {error ? <p className="mt-3 text-sm text-neon">{error}</p> : null}
              <ul className="mt-4 space-y-1 text-xs text-stone">
                {(pack && !Object.keys(checks).some((id) => id.startsWith("w"))
                  ? [{ id: "pack", name: "chain pack" }]
                  : pieces.filter((piece) => !pack || piece.group === "model")
                ).map((piece) => (
                  <li key={piece.id} className="flex justify-between gap-3">
                    <span>{piece.name}</span>
                    <span className={checks[piece.id] === "ok" ? "text-gain" : "text-stone"}>
                      {checks[piece.id] === "ok" ? "ok" : checks[piece.id] === "bad" ? "mismatch" : "waiting"}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <>
              <div className="mt-4 flex flex-wrap gap-2">
                {prompts.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    disabled={busy}
                    onClick={() => ask(prompt)}
                    className="rounded-full border border-line px-3 py-2 text-xs text-ink disabled:opacity-50"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
              <ol className="mt-6 min-h-64 space-y-4" aria-live="polite">
                {msgs.map((msg, i) => (
                  <li key={`${msg.role}-${i}`} className={msg.role === "user" ? "text-stone" : "text-ink"}>
                    <p className="text-xs text-neon">
                      {msg.role === "user" ? "you" : msg.locked ? "sherwood · canon" : "sherwood"}
                    </p>
                    <p className="mt-1 max-w-xl text-base leading-relaxed">{msg.text}</p>
                  </li>
                ))}
              </ol>
              <form
                className="mt-4 flex flex-col gap-3 border-t border-line pt-4 sm:flex-row"
                onSubmit={(e) => {
                  e.preventDefault();
                  void ask(draft);
                }}
              >
                <label className="sr-only" htmlFor="q">
                  Question
                </label>
                <input
                  id="q"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder="Ask a question"
                  className="min-w-0 flex-1 border border-line bg-bark px-3 py-3 text-base text-ink outline-none placeholder:text-stone"
                />
                <button
                  type="submit"
                  disabled={busy || !draft.trim()}
                  className="rounded-full bg-neon px-5 py-3 text-sm font-medium text-night disabled:opacity-50"
                >
                  Send
                </button>
              </form>
            </>
          )}
        </section>
        <aside className="h-fit border border-line bg-bark p-4">
          <p className="text-xs text-stone">Last step</p>
          {last ? (
            <>
              <p className="mt-2 text-lg text-ink">{last.token}</p>
              <p className="text-xs text-stone">
                roll {Math.floor(last.roll * 1000)} · {last.locked ? "locked" : "open"}
              </p>
              <ul className="mt-4 space-y-2">
                {last.top.map((item) => (
                  <li key={item.token}>
                    <div className="flex justify-between text-xs text-stone">
                      <span className={item.token === last.token ? "text-neon" : ""}>{item.token}</span>
                      <span>{Math.round(item.p * 100)}</span>
                    </div>
                    <div className="mt-1 h-1 bg-night">
                      <div className="h-1 bg-neon" style={{ width: `${Math.max(4, item.p * 100)}%` }} />
                    </div>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="mt-2 text-sm leading-relaxed text-stone">The distribution shows up after the first character.</p>
          )}
          <label className="mt-6 block text-xs text-stone">
            Temperature {temperature.toFixed(2)}
            <input
              type="range"
              min={0.3}
              max={1.4}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="mt-2 w-full accent-neon"
            />
          </label>
          <label className="mt-4 block text-xs text-stone">
            Seed
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value) || 0)}
              className="mt-2 w-full border border-line bg-night px-2 py-2 text-base text-ink"
            />
          </label>
        </aside>
      </main>
    </div>
  );
}
