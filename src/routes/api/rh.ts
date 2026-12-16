import { createFileRoute } from "@tanstack/react-router";
import { keccak_256 } from "@noble/hashes/sha3";
import { bytesToHex } from "@noble/hashes/utils";
import { RH_READ_RPCS, RH_REGISTRY } from "@/lib/sherwood/chain";

function namehash(name: string): Uint8Array {
  let node = new Uint8Array(32);
  for (const label of name.split(".").reverse()) {
    if (!label) continue;
    const labelHash = keccak_256(new TextEncoder().encode(label));
    const joined = new Uint8Array(64);
    joined.set(node, 0);
    for (let i = 0; i < labelHash.length; i++) joined[32 + i] = labelHash[i]!;
    node = new Uint8Array(keccak_256(joined));
  }
  return node;
}

async function rpc(method: string, params: unknown[]): Promise<unknown> {
  let last = "the network did not answer";
  for (const url of RH_READ_RPCS) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
      });
      const json = (await res.json()) as { result?: unknown; error?: { message?: string } };
      if (json.error) {
        last = json.error.message ?? last;
        continue;
      }
      return json.result;
    } catch (err) {
      last = err instanceof Error ? err.message : last;
    }
  }
  throw new Error(last);
}

export const Route = createFileRoute("/api/rh")({
  server: {
    handlers: {
      GET: async ({ request }) => {
        const url = new URL(request.url);
        const op = url.searchParams.get("op");
        try {
          if (op === "owner") {
            const name = (url.searchParams.get("name") ?? "").toLowerCase();
            if (!/^[a-z0-9-]{1,63}\.hood$/.test(name)) {
              return Response.json({ error: "name is not valid" }, { status: 400 });
            }
            const data = "0x02571be3" + bytesToHex(namehash(name));
            const result = (await rpc("eth_call", [{ to: RH_REGISTRY, data }, "latest"])) as string;
            const free = !result || BigInt(result) === 0n;
            return Response.json({
              name,
              free,
              owner: free ? null : `0x${result.slice(-40)}`,
            });
          }
          if (op === "tx") {
            const hash = url.searchParams.get("hash") ?? "";
            if (!/^0x[0-9a-fA-F]{64}$/.test(hash)) {
              return Response.json({ error: "not a transaction hash" }, { status: 400 });
            }
            const tx = (await rpc("eth_getTransactionByHash", [hash])) as { input?: string } | null;
            if (!tx?.input) return Response.json({ error: "transaction not found" }, { status: 404 });
            if (tx.input.length > 800_000) {
              return Response.json({ error: "pack is too large" }, { status: 413 });
            }
            return Response.json({ input: tx.input });
          }
          return Response.json({ error: "unknown" }, { status: 400 });
        } catch (err) {
          const message = err instanceof Error ? err.message : "network";
          return Response.json({ error: message }, { status: 502 });
        }
      },
    },
  },
});
