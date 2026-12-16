import { createHash, randomBytes } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { JsonRpcProvider, Wallet, formatEther, hexlify } from "ethers";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const CHUNK = 90 * 1024;
const WEIGHT_MAGIC = Buffer.from("SHWW\n");
const INDEX_MAGIC = "SHWI\n";
const CHAIN_ID = 4663;
const RPCS = ["https://robinhood-rpc.publicnode.com", "https://rpc.mainnet.chain.robinhood.com"];
const KEY_PATH = join(ROOT, "secrets", "publisher.key");
const STATE_PATH = join(ROOT, "secrets", "publish-state.json");

function sha256(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function floorGas(data) {
  let zeros = 0;
  for (const byte of data) if (byte === 0) zeros++;
  const tokens = zeros + (data.length - zeros) * 4;
  return 21_000n + BigInt(tokens) * 10n;
}

function loadBlob() {
  const packed = join(ROOT, "artifacts/sherwood15/weights.bin");
  if (existsSync(packed)) {
    const meta = JSON.parse(readFileSync(join(ROOT, "artifacts/sherwood15/manifest.json"), "utf8"));
    return { meta, blob: readFileSync(packed), questionsPath: join(ROOT, "artifacts/sherwood15/questions.txt") };
  }
  const meta = JSON.parse(readFileSync(join(ROOT, "public/sherwood/net/manifest.json"), "utf8"));
  const blob = Buffer.concat(meta.pieces.map((piece) => readFileSync(join(ROOT, "public", piece.file))));
  return { meta, blob, questionsPath: join(ROOT, "public/sherwood/canon/09-questions.txt") };
}

function split(blob) {
  const parts = [];
  for (let i = 0; i < blob.length; i += CHUNK) parts.push(blob.subarray(i, i + CHUNK));
  return parts;
}

function loadState(count) {
  if (!existsSync(STATE_PATH)) return { pieces: Array(count).fill(null), index: null };
  const saved = JSON.parse(readFileSync(STATE_PATH, "utf8"));
  const pieces = Array(count).fill(null);
  for (let i = 0; i < count; i++) pieces[i] = saved.pieces?.[i] ?? null;
  return { pieces, index: saved.index ?? null };
}

function saveState(state) {
  writeFileSync(STATE_PATH, JSON.stringify(state, null, 2));
}

async function provider() {
  let last = "rpc";
  for (const url of RPCS) {
    try {
      const next = new JsonRpcProvider(url, CHAIN_ID, { staticNetwork: true });
      const id = await next.send("eth_chainId", []);
      if (Number(id) !== CHAIN_ID) throw new Error(`wrong chain ${id}`);
      return next;
    } catch (err) {
      last = err instanceof Error ? err.message : last;
    }
  }
  throw new Error(last);
}

function wallet(net) {
  mkdirSync(dirname(KEY_PATH), { recursive: true });
  let hex = "";
  if (existsSync(KEY_PATH)) hex = readFileSync(KEY_PATH, "utf8").trim().replace(/^0x/, "");
  if (!/^[0-9a-fA-F]{64}$/.test(hex)) {
    hex = randomBytes(32).toString("hex");
    writeFileSync(KEY_PATH, `${hex}\n`, { mode: 0o600 });
    chmodSync(KEY_PATH, 0o600);
  }
  return new Wallet(`0x${hex}`, net);
}

async function sendData(signer, data) {
  const gasLimit = floorGas(data) + 1_000n;
  let last = "send failed";
  for (let attempt = 0; attempt < 3; attempt++) {
    const nonce = await signer.provider.getTransactionCount(signer.address, "latest");
    try {
      const tx = await signer.sendTransaction({
        to: signer.address,
        data: hexlify(data),
        gasLimit,
        nonce,
      });
      const receipt = await tx.wait();
      if (!receipt || receipt.status !== 1) throw new Error(`transaction failed ${tx.hash}`);
      return tx.hash;
    } catch (err) {
      last = err instanceof Error ? err.message : String(err);
      if (!last.includes("nonce")) break;
    }
  }
  throw new Error(last);
}

async function main() {
  const { meta, blob, questionsPath } = loadBlob();
  const parts = split(blob);
  const net = await provider();
  const signer = wallet(net);
  const state = loadState(parts.length);
  const fee = await net.getFeeData();
  const maxFee = fee.maxFeePerGas ?? fee.gasPrice ?? 0n;
  const sample = Buffer.concat([WEIGHT_MAGIC, Buffer.alloc(CHUNK, 1)]);
  const gas = floorGas(sample);
  const need = gas * BigInt(parts.length + 1) * maxFee;
  const balance = await net.getBalance(signer.address);
  console.log(`address ${signer.address}`);
  console.log(`pieces ${parts.length} · chunk ${CHUNK} bytes · balance ${formatEther(balance)} ETH`);
  if (balance < need) {
    console.log(`fund at least ${formatEther(need)} ETH on Robinhood Chain, then run this again`);
    process.exit(2);
  }
  for (let i = 0; i < parts.length; i++) {
    if (state.pieces[i]) {
      console.log(`piece ${i + 1} already ${state.pieces[i]}`);
      continue;
    }
    const payload = Buffer.concat([WEIGHT_MAGIC, parts[i]]);
    console.log(`piece ${i + 1}/${parts.length} · ${payload.length} bytes · gas ${floorGas(payload)}`);
    state.pieces[i] = await sendData(signer, payload);
    saveState(state);
    console.log(state.pieces[i]);
  }
  if (!state.index) {
    const questions = readFileSync(questionsPath, "utf8");
    const index =
      INDEX_MAGIC +
      JSON.stringify({
        v: 1,
        manifest: {
          d: meta.d,
          nLayer: meta.nLayer,
          nHead: meta.nHead,
          dFf: meta.dFf,
          seq: meta.seq,
          chars: meta.chars,
          tensors: meta.tensors,
        },
        questions,
        pieces: parts.map((part, i) => ({
          id: `w${String(i).padStart(2, "0")}`,
          tx: state.pieces[i],
          sha256: sha256(part),
        })),
      });
    console.log("index");
    state.index = await sendData(signer, Buffer.from(index));
    saveState(state);
  }
  console.log(`index ${state.index}`);
  console.log(`ask ?pack=${state.index}`);
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
