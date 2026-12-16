import type { Piece } from "./manifest";

/** 90 KB slices of the weight blob, in order, each its own Robinhood Chain transaction. */
export const CHAIN_WEIGHT_TXS = [
  "0xc2535ebb1d3dfaf9d19deec00884d12553cfef43fde7102954d4e0ff264ab486",
  "0xb5d172fcc28f347ac36656c0d3b7b12bce55e699645868a96670f4d2090ddf5f",
  "0xf70cb44303fb3719169d8732176be566504036e9a5da017284899c6a29a63884",
  "0xb021f96ad0b656bca22a7ecf93ef575787816b21a35e5afac40b21c64ffa30f5",
  "0x516cfdf31fef6d1e70271cae483f9b5b6e22cc1cf54cfaa82cacde4d87c1a664",
  "0x8b1c9fd365b35e50d5660f46b008ffc85adba1f87262baac476dbe9763ab4d47",
  "0xc621c93b978b6213cc8342f4a01e0baf9fd3311ac2c00033e82301e43e93c1c4",
  "0xcf7fa9eb8b62a6940f3e1872ad9c72b8b482e4b7034afb9b469838893cb1b3ce",
  "0x1c11a8cd57f42a9490e927e321aa63645d5cf447fa1da2fbead1925e25f57113",
  "0xff24ac20fecca2d67fe053e52405bb0c08ab91ab549ce9d4be18bebc9e24333b",
  "0xb2c1fe8656d689e12be63bad457bb510941a9d1525307b2616662c2452d5ef33",
  "0x5c726f40b79c9992f25c15746540bde1a542aea06eab7aa5614f60b62a188e8a",
  "0x1c879dc24d8f4cc49c48cba9f8f78b9191efcfd23e4f9e049b1b715da043b7f8",
  "0xb9691b9c7faa0acac8bb43fdd904ea9a24ed7943a5881a9ab9f81011c70c55de",
  "0x9b2844a6ecb5d394d4593abee811e1b71bae0a39b99d93534876330f6551032e",
  "0x73eaa72165efe2978a37db4cee4ea13f42fe554de52eeef818034374a6f6590e",
  "0x958ffdd0fd0edaec9e0a5b009a9e00cfc35cb8a7fb0f90a9e4b3fb15d0cb6f0f",
  "0xa3bf87f1b7daebc6e302b59b882db1ef52a1486234b236227bce7675f2552ea5",
  "0xba407430875ab44ea9a98ac8f13f02356f9cfe01b356f2aec436b900c6cd28cb",
  "0x8d9a1b6ca23f7cf1e0a7164dda0b871c8cfc764235fe5cd091d3aeb3ff08760e",
  "0xffe9f7d936c20a3e6637288752d16f47eaa33347df5cdcfe1438bbd0dbe36dd9",
  "0xc34e4b3c8824f0ae4a3e0068cfc11faba20d5884b717a9f428ba2a4cef68c0cc",
  "0x8d85c9c1da3ce0a61986a7cd1585a7c3cf7114c71eccefeb1499c4c380f2622a",
  "0xfeaedbd169c9f269b828d893ebede1aa3c877cbe778ef2927137d5a8a461eab3",
  "0xcb16ba131e06561adece5fb854329dda5561930aff5bc688232c2be622e7d8b2",
  "0x206107fc247485a82c11e18ff8d36a8f0d4ee68f1285e1c1821bef236efa82b3",
  "0x7d08203db588649f0d7546c15a7eda8452233cde517ec797eeaa9aad4286730f",
  "0xea38d255adc7efaaae9261290ed6c0d3d7a90031fc6524312583ec5022b1ff62",
];

const TEXT_TXS: Record<string, string> = {
  spec: "0x2b0fb1d9d036ae1d431b7047217ad4d10bc444d6d1d7a3db5846d5133c8983c0",
  manifest: "0x1b414a954532cef5da6d465b8250537032ef8831f098338c86ab4cfdf749b047",
  "01-neon": "0x54170619dfe1be4868bb6f60b903d9882e74693b828d304a044a8094e64b1b94",
  "02-chain": "0xb0f65e3fd85af9f294a2df7ba388906465565676b0e70c947d2a49a5d0f777e0",
  "03-gas": "0x52caf4233c5e050bde4e73d2a71188ebae0090a22ca478b740ceea010bd375f4",
  "04-names": "0xe04595f9d5ec07909f0e8c41663e441dd6d1754752b84d83f1e4454b0d586748",
  "05-book": "0x1c014a4539182c0f659424e04a31439bf88e95e0b6ce24e02796a2a12ceb47ae",
  "06-hood": "0x9b85f0144e31956ff4a901b3513896964f43e8a9e64ef357c634b8cf8b7becb8",
  "07-parts": "0x9b3e13e8e60c45797c3337624a967b711ea7bdad000ec230dc2eddaa1a337a3a",
  "08-machine": "0x272b229a19a849b93469f57cdba1d541b39677ccb2dd17e2c3d7ac6075439d97",
  "09-questions": "0x3ccc77ac7ac4a6619547723bcaf8df22a5d6019c3c3e88f2a3d93ecd4d4ec493",
};

const CHUNK = 90 * 1024;

export function txsFor(piece: Piece, all: Piece[]): string[] {
  const text = TEXT_TXS[piece.id];
  if (text) return [text];
  if (piece.group !== "model") return [];
  let offset = 0;
  for (const item of all) {
    if (item.group !== "model") continue;
    if (item.id === piece.id) {
      const start = Math.floor(offset / CHUNK);
      const end = Math.floor((offset + item.bytes - 1) / CHUNK);
      return CHAIN_WEIGHT_TXS.slice(start, end + 1);
    }
    offset += item.bytes;
  }
  return [];
}
