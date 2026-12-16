import { createFileRoute, Link } from "@tanstack/react-router";
import { Topbar } from "@/components/topbar";
import { PUBLISHED_PACK, RH_EXPLORER } from "@/lib/sherwood/chain";
import { pieces } from "@/lib/sherwood/manifest";

export const Route = createFileRoute("/")({ component: Home });

const groupLabel = { model: "Model", kod: "Spec", kanon: "Canon" } as const;

function formatBytes(n: number) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

function Home() {
  const bytes = pieces.reduce((sum, piece) => sum + piece.bytes, 0);
  return (
    <div className="min-h-dvh">
      <Topbar />
      <main className="mx-auto max-w-5xl px-4 py-10">
        <p className="text-xs tracking-[0.22em] text-neon">ROBINHOOD CHAIN · {pieces.length}/{pieces.length}</p>
        <h1 className="mt-3 max-w-xl font-display text-5xl leading-none text-ink sm:text-7xl">
          Sherwood
        </h1>
        <p className="mt-4 max-w-xl text-base leading-relaxed text-stone">
          A small language model that runs on this phone or computer. Nothing you type is uploaded. sherwoodai.hood is
          the name on Robinhood Chain.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to="/ask" search={{ pack: "" }} className="rounded-full bg-neon px-5 py-3 text-sm font-medium text-night">
            Open the model
          </Link>
          <Link
            to="/ask"
            search={{ pack: PUBLISHED_PACK }}
            className="rounded-full border border-line px-5 py-3 text-sm text-ink"
          >
            Read the chain pack
          </Link>
          <p className="self-center text-xs text-stone">Not affiliated with Robinhood Markets.</p>
        </div>

        <dl className="mt-10 grid grid-cols-2 gap-px overflow-hidden rounded-card border border-line bg-line sm:grid-cols-4">
          {[
            ["Pieces", String(pieces.length)],
            ["Pack", formatBytes(bytes)],
            ["Memory", "160 chars"],
            ["Leaves", "nothing"],
          ].map(([k, v]) => (
            <div key={k} className="bg-bark px-4 py-4">
              <dt className="text-xs text-stone">{k}</dt>
              <dd className="mt-1 text-lg text-ink">{v}</dd>
            </div>
          ))}
        </dl>

        <ol className="mt-10 grid gap-4 sm:grid-cols-4">
          {[
            ["01", "Split", "Canon, spec, and weights are separate files."],
            ["02", "Digest", "Each file has a fixed SHA-256."],
            ["03", "Match", "A bad piece does not open the model."],
            ["04", "Sample", "Next character, temperature, seed."],
          ].map(([n, t, d]) => (
            <li key={n} className="border-t border-line pt-3">
              <p className="text-xs text-neon">{n}</p>
              <p className="mt-1 text-ink">{t}</p>
              <p className="mt-1 text-sm leading-relaxed text-stone">{d}</p>
            </li>
          ))}
        </ol>

        <h2 className="mt-12 font-display text-3xl text-ink">Pieces</h2>
        <div className="mt-4 w-full max-w-full overflow-x-auto border-t border-line">
          <table className="w-full min-w-[36rem] text-left text-sm">
            <thead className="text-xs text-stone">
              <tr>
                <th className="py-3 pr-3 font-medium">#</th>
                <th className="py-3 pr-3 font-medium">Group</th>
                <th className="py-3 pr-3 font-medium">Piece</th>
                <th className="py-3 pr-3 font-medium">Bytes</th>
                <th className="py-3 font-medium">SHA-256</th>
              </tr>
            </thead>
            <tbody>
              {pieces.map((piece, i) => (
                <tr key={piece.id} className="border-t border-line">
                  <td className="py-3 pr-3 text-stone">{String(i + 1).padStart(2, "0")}</td>
                  <td className="py-3 pr-3 text-gain">{groupLabel[piece.group]}</td>
                  <td className="py-3 pr-3 text-ink">{piece.name}</td>
                  <td className="py-3 pr-3 text-stone">{piece.bytes}</td>
                  <td className="py-3 text-stone" title={piece.sha256}>
                    {piece.sha256.slice(0, 12)}…
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-6 max-w-2xl text-sm leading-relaxed text-stone">
          Pieces are checked in the browser, then the model runs on your machine. The weights are on Robinhood Chain
          in 28 pieces. The index transaction points at them.{" "}
          <a className="text-neon" href={`${RH_EXPLORER}/tx/${PUBLISHED_PACK}`}>
            View the index
          </a>
          . Sherwood is not affiliated with Robinhood Markets.
        </p>
      </main>
    </div>
  );
}
