import { createFileRoute, Link } from "@tanstack/react-router";
import { useState } from "react";
import { Foot, Mast } from "@/components/mast";
import { PUBLISHED_PACK, RH_EXPLORER } from "@/lib/sherwood/chain";
import { pieces, type Piece } from "@/lib/sherwood/manifest";
import { txsFor } from "@/lib/sherwood/txs";

export const Route = createFileRoute("/")({ component: Home });

const groupLabel = { model: "Weights", kod: "Spec", kanon: "Canon" } as const;

function txUrl(hash: string) {
  return `${RH_EXPLORER}/tx/${hash}`;
}

function shortTx(hash: string) {
  return `${hash.slice(0, 10)}…${hash.slice(-4)}`;
}

function TxLinks({ hashes }: { hashes: string[] }) {
  return (
    <span className="flex flex-wrap gap-x-3 gap-y-1">
      {hashes.map((hash) => (
        <a key={hash} className="text-neon" href={txUrl(hash)} target="_blank" rel="noreferrer">
          {shortTx(hash)}
        </a>
      ))}
    </span>
  );
}

function formatBytes(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function Home() {
  const bytes = pieces.reduce((sum, piece) => sum + piece.bytes, 0);
  const [picked, setPicked] = useState<Piece | null>(pieces[0] ?? null);
  const groups = (["model", "kanon", "kod"] as const).filter((group) => pieces.some((piece) => piece.group === group));

  return (
    <div className="min-h-dvh bg-night text-ink">
      <Mast page="tracker" />
      <div className="sw-head" style={{ paddingTop: 0 }}>
        <div className="sw-nfo">
          <div>
            <div className="sw-hr">
              <span>
                --[ <b>Sherwood</b> ]
              </span>
              <span className="dash">{"-".repeat(160)}</span>
            </div>
            <pre>
              {`  release ........ sherwood v0.1
  chain .......... Robinhood Chain, id 4663
  canon .......... public Robinhood texts
  name ........... sherwoodai.hood
  ask it ......... `}
              <Link to="/ask" search={{ pack: "" }}>
                /ask
              </Link>
            </pre>
          </div>
          <div>
            <div className="sw-hr">
              <span>
                --[ <b>what it is</b> ]
              </span>
              <span className="dash">{"-".repeat(160)}</span>
            </div>
            <p className="sw-shout">
              A small language model trained on public Robinhood texts. The weights are split, hashed, and written on
              Robinhood Chain. The browser checks every piece, then the sentence is built on your machine.
            </p>
          </div>
          <div className="sw-hr" style={{ gridColumn: "1 / -1" }}>
            <span className="dash">{"-".repeat(180)}</span>
          </div>
        </div>
      </div>

      <main className="sw-main">
        <p className="sw-lede">
          Sherwood is its own model. {pieces.length} pieces, {formatBytes(bytes)}. Each one has a SHA-256. A mismatch
          does not open the model. Gas is ETH. The name on the chain is sherwoodai.hood.
        </p>

        <section className="sw-panel sw-status" aria-label="Progress">
          <div>
            <div>
              <span className="sw-big">{pieces.length}</span>
              <span className="sw-of">of {pieces.length}</span>
            </div>
            <p className="mt-1 text-[13px] text-stone">pieces checked by hash</p>
          </div>
          <div>
            <p className="sw-phase">Ready on Robinhood Chain</p>
            <p className="m-0 max-w-[62ch] text-stone">
              The index transaction lists the weight pieces. Open the model and it loads here, on this phone or
              computer.
            </p>
            <p className="mt-2">
              <Link to="/ask" search={{ pack: "" }} className="sw-go">
                Ask Sherwood
              </Link>
            </p>
          </div>
          <div className="sw-meter" role="progressbar" aria-valuenow={100} aria-valuemin={0} aria-valuemax={100}>
            <span style={{ width: "100%" }} />
          </div>
          <p className="col-span-full mt-1 text-[13px] text-stone">
            {formatBytes(bytes)} checked ·{" "}
            <a className="text-neon" href={`${RH_EXPLORER}/tx/${PUBLISHED_PACK}`}>
              index on Robinhood Chain
            </a>
          </p>
        </section>

        <section className="sw-panel">
          <h2 className="sw-h2">The {pieces.length} pieces</h2>
          {groups.map((group) => (
            <div key={group} className="mt-4">
              <p className="sw-tag mb-2">{groupLabel[group]}</p>
              <ul className="sw-cells">
                {pieces
                  .filter((piece) => piece.group === group)
                  .map((piece) => {
                    const txs = txsFor(piece, pieces);
                    const first = txs[0];
                    return (
                      <li key={piece.id}>
                        <a
                          className={`sw-cell ok${picked?.id === piece.id ? " outline outline-2 outline-offset-2 outline-ink" : ""}`}
                          href={first ? txUrl(first) : undefined}
                          target="_blank"
                          rel="noreferrer"
                          aria-label={`${piece.name} transaction`}
                          onClick={() => setPicked(piece)}
                        />
                      </li>
                    );
                  })}
              </ul>
            </div>
          ))}
          {picked ? (
            <div className="mt-5 border-t border-line pt-3 text-[13.5px] text-stone">
              <p className="font-mono text-[13px] text-ink">{picked.name}</p>
              <p>
                {groupLabel[picked.group]} · {formatBytes(picked.bytes)} · digest matches
              </p>
              <TxLinks hashes={txsFor(picked, pieces)} />
              <p className="break-all">{picked.sha256}</p>
            </div>
          ) : null}
        </section>

        <section className="sw-panel">
          <h2 className="sw-h2">How it goes on</h2>
          <ol className="sw-how">
            <li>The model is cut into pieces small enough for a wallet to write.</li>
            <li>Each piece is one transaction on Robinhood Chain, an Ethereum layer two. Gas is paid in ETH.</li>
            <li>The browser fetches the piece and checks SHA-256. A bad digest never opens the model.</li>
            <li>Ask builds the next characters on your device. The question stays here.</li>
          </ol>
        </section>

        <section className="sw-panel">
          <h2 className="sw-h2">Every piece</h2>
          <div className="overflow-x-auto">
            <table className="sw-table">
              <thead>
                <tr>
                  <th className="num">#</th>
                  <th>Piece</th>
                  <th className="num">Bytes</th>
                  <th>SHA-256</th>
                  <th>Transaction</th>
                </tr>
              </thead>
              <tbody>
                {pieces.map((piece, i) => (
                  <tr key={piece.id}>
                    <td className="num">{String(i + 1).padStart(2, "0")}</td>
                    <td>
                      <span className="name">{piece.name}</span>
                      <span className="block text-[12.5px] text-[#808080]">{groupLabel[piece.group]}</span>
                    </td>
                    <td className="num">{piece.bytes}</td>
                    <td className="break-all font-mono text-[12px]">{piece.sha256.slice(0, 16)}…</td>
                    <td>
                      <TxLinks hashes={txsFor(piece, pieces)} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>
      <Foot />
    </div>
  );
}
