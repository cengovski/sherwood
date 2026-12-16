import { createFileRoute, Link } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { Topbar } from "@/components/topbar";
import {
  HOOD_APP,
  NAME_CANDIDATES,
  PUBLISHED_PACK,
  RH_CHAIN_HEX,
  RH_CHAIN_ID,
  RH_EXPLORER,
  RH_RPC,
  encodePack,
  utf8ToHex,
} from "@/lib/sherwood/chain";
import { fetchPiece, pieces, trainTexts } from "@/lib/sherwood/engine";

export const Route = createFileRoute("/admin")({ component: Admin });

type NameRow = { name: string; free: boolean | null; owner: string | null; error?: string };

type Eth = {
  request: (args: { method: string; params?: unknown[] }) => Promise<unknown>;
};

function ethereum(): Eth | null {
  if (typeof window === "undefined") return null;
  const eth = (window as unknown as { ethereum?: Eth }).ethereum;
  return eth ?? null;
}

function short(addr: string) {
  return `${addr.slice(0, 6)}…${addr.slice(-4)}`;
}

function Admin() {
  const [names, setNames] = useState<NameRow[]>(
    NAME_CANDIDATES.map((name) => ({ name, free: null, owner: null })),
  );
  const [texts, setTexts] = useState<Record<string, string>>({});
  const [account, setAccount] = useState("");
  const [status, setStatus] = useState("");
  const [tx, setTx] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancel = false;
    void (async () => {
      const next: NameRow[] = [];
      for (const name of NAME_CANDIDATES) {
        try {
          const res = await fetch(`/api/rh?op=owner&name=${name}`);
          const body = (await res.json()) as { free?: boolean; owner?: string | null; error?: string };
          next.push({
            name,
            free: Boolean(body.free),
            owner: body.owner ?? null,
            error: body.error,
          });
        } catch {
          next.push({ name, free: null, owner: null, error: "unread" });
        }
      }
      if (!cancel) setNames(next);
    })();
    return () => {
      cancel = true;
    };
  }, []);

  useEffect(() => {
    let cancel = false;
    void (async () => {
      try {
        const loaded: Record<string, string> = {};
        for (const piece of pieces) {
          if (piece.group === "model" || piece.id === "manifest") continue;
          const { text } = await fetchPiece(piece);
          loaded[piece.id] = text;
        }
        if (!cancel) setTexts(loaded);
      } catch (err) {
        if (!cancel) setStatus(err instanceof Error ? err.message : "Canon could not be read");
      }
    })();
    return () => {
      cancel = true;
    };
  }, []);

  async function connect() {
    const eth = ethereum();
    if (!eth) {
      setStatus("No wallet in this browser. Open MetaMask or Rabby.");
      return;
    }
    const accounts = (await eth.request({ method: "eth_requestAccounts" })) as string[];
    const from = accounts[0] ?? "";
    setAccount(from);
    try {
      await eth.request({
        method: "wallet_switchEthereumChain",
        params: [{ chainId: RH_CHAIN_HEX }],
      });
    } catch (err) {
      const code = (err as { code?: number }).code;
      if (code !== 4902) throw err;
      await eth.request({
        method: "wallet_addEthereumChain",
        params: [
          {
            chainId: RH_CHAIN_HEX,
            chainName: "Robinhood Chain",
            nativeCurrency: { name: "Ether", symbol: "ETH", decimals: 18 },
            rpcUrls: [RH_RPC],
            blockExplorerUrls: [RH_EXPLORER],
          },
        ],
      });
    }
    setStatus(`Wallet ${short(from)} · chain ${RH_CHAIN_ID}`);
  }

  async function writeChain() {
    const eth = ethereum();
    if (!eth || !account) {
      setStatus("Connect the wallet to Robinhood Chain first.");
      return;
    }
    setBusy(true);
    setStatus("Building a text pack from the canon…");
    try {
      const files: Record<string, string> = { ...texts };
      const weights = trainTexts(Object.values(texts));
      files.weights = JSON.stringify(weights);
      const payload = encodePack(files);
      const data = utf8ToHex(payload);
      setStatus("Waiting for the wallet. Gas is ETH on Robinhood Chain.");
      const hash = (await eth.request({
        method: "eth_sendTransaction",
        params: [{ from: account, to: account, value: "0x0", data }],
      })) as string;
      setTx(hash);
      setStatus("The pack was written into the transaction.");
    } catch (err) {
      setStatus(err instanceof Error ? err.message : "Transaction cancelled");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-dvh">
      <Topbar />
      <main className="mx-auto max-w-5xl px-4 py-8">
        <p className="text-xs tracking-[0.22em] text-neon">ADMIN · ROBINHOOD CHAIN</p>
        <h1 className="mt-2 font-display text-4xl text-ink">Write to chain</h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-stone">
          The site stays an HTTP page. The text pack goes inside a Robinhood Chain transaction, and the browser
          reads it back. A .hood name does not host the site. It points at a URL. Names are bought in the wallet,
          not here.
        </p>

        <section className="mt-8 grid gap-px overflow-hidden border border-line bg-line sm:grid-cols-3">
          {[
            ["Chain", "4663"],
            ["Gas", "ETH"],
            ["Explorer", "Blockscout"],
          ].map(([k, v]) => (
            <div key={k} className="bg-bark px-4 py-4">
              <p className="text-xs text-stone">{k}</p>
              <p className="mt-1 text-ink">{v}</p>
            </div>
          ))}
        </section>

        <section className="mt-8">
          <h2 className="font-display text-2xl text-ink">Name</h2>
          <ul className="mt-3 divide-y divide-line border-y border-line">
            {names.map((row) => (
              <li key={row.name} className="flex flex-wrap items-center justify-between gap-2 py-3 text-sm">
                <span className="text-ink">{row.name}</span>
                <span className={row.free ? "text-gain" : "text-stone"}>
                  {row.free === null ? "checking" : row.free ? "free · 5+ letters, about $5/yr" : `taken · ${row.owner ? short(row.owner) : ""}`}
                </span>
              </li>
            ))}
          </ul>
          <a
            href={HOOD_APP}
            className="mt-4 inline-flex rounded-full bg-neon px-5 py-3 text-sm font-medium text-night"
          >
            Search on hood.ag
          </a>
          <p className="mt-3 max-w-2xl text-sm leading-relaxed text-stone">
            sherwoodai.hood is registered to your wallet. If hood.ag still says zero names, the index is behind the
            chain. Put the published URL on the name record, then append the pack hash.
          </p>
        </section>

        <section className="mt-8 border border-line bg-bark p-4">
          <h2 className="font-display text-2xl text-ink">Weights</h2>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-stone">
            The browser wallet cannot sign these pieces, and the chain itself rejects anything near 250 KB. A separate
            key publishes the weights directly, in 90 KB pieces plus one index. Fund that address with ETH, then the
            publisher sends them. The canon text can still be written from this page.
          </p>
        </section>

        <section className="mt-10">
          <h2 className="font-display text-2xl text-ink">Canon</h2>
          <p className="mt-2 text-sm text-stone">Edits go public only when you write them onchain.</p>
          <div className="mt-4 space-y-4">
            {pieces
              .filter((piece) => piece.group === "kanon" || piece.id === "spec")
              .map((piece) => (
                <label key={piece.id} className="block text-xs text-stone">
                  {piece.name}
                  <textarea
                    value={texts[piece.id] ?? ""}
                    onChange={(e) => setTexts((prev) => ({ ...prev, [piece.id]: e.target.value }))}
                    rows={piece.id === "09-questions" ? 8 : 4}
                    className="mt-2 w-full border border-line bg-bark px-3 py-2 text-base leading-relaxed text-ink outline-none"
                  />
                </label>
              ))}
          </div>
        </section>

        <section className="mt-10 border-t border-line pt-6">
          <div className="flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => void connect().catch((err: unknown) => setStatus(err instanceof Error ? err.message : "wallet"))}
              className="rounded-full border border-line px-5 py-3 text-sm text-ink"
            >
              {account ? short(account) : "Connect wallet"}
            </button>
            <button
              type="button"
              disabled={busy || !account || Object.keys(texts).length === 0}
              onClick={() => void writeChain()}
              className="rounded-full border border-line px-5 py-3 text-sm text-ink disabled:opacity-50"
            >
              {busy ? "Writing" : "Write the text"}
            </button>
          </div>
          {status ? <p className="mt-4 text-sm text-stone">{status}</p> : null}
          <div className="mt-4 text-sm">
            <a className="text-neon" href={`${RH_EXPLORER}/tx/${tx || PUBLISHED_PACK}`}>
              Open the transaction
            </a>
            <p className="mt-2 text-stone">
              Public ask link:{" "}
              <Link to="/ask" search={{ pack: tx || PUBLISHED_PACK }} className="text-ink">
                /ask?pack={(tx || PUBLISHED_PACK).slice(0, 10)}…
              </Link>
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
