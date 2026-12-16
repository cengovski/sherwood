import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { Foot, Mast } from "@/components/mast";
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
    <div className="min-h-dvh bg-night text-ink">
      <Mast page="ask" />
      <main className="sw-main">
        <p className="sw-lede">
          A small model of public Robinhood texts. It runs in your browser. Every piece is checked against its SHA-256
          before use.
        </p>
        {phase !== "ready" ? (
          <section className="sw-panel">
            <div className="flex flex-wrap items-baseline justify-between gap-3">
              <p>
                <b>Loading Sherwood</b>{" "}
                <span className="text-[12.5px] text-stone">
                  {pack ? "read from Robinhood Chain" : "files on this site, or the chain if a file is missing"}
                </span>
              </p>
              <p className="font-mono text-[12.5px] text-[#808080]">
                {phase === "loading" ? "checking digests" : phase === "error" ? "stopped" : "waiting"}
              </p>
            </div>
            <ul className="sw-cells mt-3">
              {(pack && !Object.keys(checks).some((id) => id.startsWith("w"))
                ? [{ id: "pack", name: "chain pack" }]
                : pieces.filter((piece) => !pack || piece.group === "model")
              ).map((piece) => (
                <li key={piece.id}>
                  <span
                    className={`sw-cell${checks[piece.id] === "ok" ? " ok" : ""}${checks[piece.id] === "bad" ? " bad" : ""}`}
                    title={piece.name}
                  />
                </li>
              ))}
            </ul>
            <button type="button" onClick={load} disabled={phase === "loading"} className="sw-go mt-4">
              {phase === "loading" ? "Checking" : "Load model"}
            </button>
            {error ? <p className="mt-3 text-sm text-neon">{error}</p> : null}
          </section>
        ) : (
          <section className="sw-panel">
            <form
              className="sw-ask"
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
                placeholder="Ask about Robinhood, or start a sentence"
                autoComplete="off"
              />
              <button type="submit" disabled={busy || !draft.trim()}>
                Ask
              </button>
            </form>
            <div className="sw-examples">
              {prompts.map((prompt) => (
                <button key={prompt} type="button" className="sw-ex" disabled={busy} onClick={() => ask(prompt)}>
                  {prompt}
                </button>
              ))}
            </div>
            <div className="sw-cols">
              <div>
                <h2 className="sw-h2">The model</h2>
                <div className="sw-card" aria-live="polite">
                  {msgs.length === 0 ? (
                    <p className="text-stone">The answer shows here. A line taken from the canon is marked.</p>
                  ) : (
                    msgs.map((msg, i) => (
                      <p key={`${msg.role}-${i}`} className={msg.role === "user" ? "text-stone" : "mt-3 text-base leading-relaxed"}>
                        <span className="mr-2 font-mono text-[11px] text-neon">
                          {msg.role === "user" ? "you" : msg.locked ? "canon" : "sherwood"}
                        </span>
                        {msg.text}
                      </p>
                    ))
                  )}
                </div>
              </div>
              <aside>
                <h2 className="sw-h2">Last step</h2>
                <div className="sw-card">
                  {last ? (
                    <>
                      <p className="text-lg text-ink">{last.token}</p>
                      <p className="text-xs text-stone">
                        roll {Math.floor(last.roll * 1000)} · {last.locked ? "canon" : "open"}
                      </p>
                      <ul className="mt-4 space-y-2">
                        {last.top.map((item) => (
                          <li key={item.token}>
                            <div className="flex justify-between text-xs text-stone">
                              <span className={item.token === last.token ? "text-neon" : ""}>{item.token}</span>
                              <span>{Math.round(item.p * 100)}</span>
                            </div>
                            <div className="sw-bar">
                              <span style={{ width: `${Math.max(4, item.p * 100)}%` }} />
                            </div>
                          </li>
                        ))}
                      </ul>
                    </>
                  ) : (
                    <p className="text-sm leading-relaxed text-stone">The distribution shows up after the first character.</p>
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
                      className="mt-2 w-full accent-[#00c805]"
                    />
                  </label>
                  <label className="mt-4 block text-xs text-stone">
                    Seed
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Number(e.target.value) || 0)}
                      className="mt-2 w-full border border-[#333] bg-night px-2 py-2 text-base text-ink"
                    />
                  </label>
                </div>
              </aside>
            </div>
          </section>
        )}
      </main>
      <Foot />
    </div>
  );
}
