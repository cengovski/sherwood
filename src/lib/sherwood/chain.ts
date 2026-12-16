export const RH_CHAIN_ID = 4663;
export const RH_CHAIN_HEX = "0x1237";
export const RH_RPC = "https://rpc.mainnet.chain.robinhood.com";
export const RH_READ_RPCS = [
  "https://robinhood-rpc.publicnode.com",
  "https://rpc.mainnet.chain.robinhood.com",
];
export const RH_EXPLORER = "https://robinhoodchain.blockscout.com";
export const RH_REGISTRY = "0x3E717dc89AAF4605b607324329EEeB0a8B3C8A1c";
export const HOOD_APP = "https://www.hood.ag";
export const PACK_MAGIC = "SHW1\n";
export const WEIGHT_MAGIC = "SHWW\n";
export const INDEX_MAGIC = "SHWI\n";
export const PUBLISHED_PACK =
  "0xdf48f97bed4cbdb457d015c3d5a35d1b698b6060cfe7e2b02c909cccbf68f7ce";

export const NAME_CANDIDATES = ["sherwoodai.hood", "sherwood.hood"] as const;

export type ChainPack = { v: 1; files: Record<string, string> };

export function encodePack(files: Record<string, string>): string {
  return PACK_MAGIC + JSON.stringify({ v: 1, files });
}

export function decodePack(text: string): ChainPack {
  const raw = text.startsWith(PACK_MAGIC) ? text.slice(PACK_MAGIC.length) : text;
  const data = JSON.parse(raw) as ChainPack;
  if (data.v !== 1 || typeof data.files?.weights !== "string") {
    throw new Error("This transaction is not a Sherwood pack");
  }
  return data;
}

export function utf8ToHex(text: string): string {
  return bytesToHex(new TextEncoder().encode(text));
}

const HEX = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, "0"));

export function bytesToHex(bytes: Uint8Array): string {
  let hex = "0x";
  for (let i = 0; i < bytes.length; i++) hex += HEX[bytes[i]!]!;
  return hex;
}

export function hexToBytes(hex: string): Uint8Array {
  const clean = hex.startsWith("0x") ? hex.slice(2) : hex;
  if (clean.length % 2 !== 0) throw new Error("Bad transaction data");
  const bytes = new Uint8Array(clean.length / 2);
  for (let i = 0; i < bytes.length; i++) bytes[i] = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  return bytes;
}

export async function readCalldata(hash: string): Promise<Uint8Array> {
  let last = "the network did not answer";
  for (const url of RH_READ_RPCS) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "eth_getTransactionByHash",
          params: [hash],
        }),
      });
      const json = (await res.json()) as {
        result?: { input?: string };
        error?: { message?: string };
      };
      const input = json.result?.input;
      if (input && input !== "0x") return hexToBytes(input);
      last = json.error?.message ?? "empty transaction";
    } catch (err) {
      last = err instanceof Error ? err.message : last;
    }
  }
  throw new Error(last);
}

export function hexToUtf8(hex: string): string {
  return new TextDecoder().decode(hexToBytes(hex));
}

export function calldataGas(byteLength: number): string {
  const gas = 21_000 + byteLength * 16 + 50_000;
  return `0x${gas.toString(16)}`;
}
