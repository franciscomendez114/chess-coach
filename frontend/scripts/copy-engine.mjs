// Copies the single-threaded Stockfish build and its licence to public/engine.
import { copyFileSync, mkdirSync } from "node:fs";

const from = new URL("../node_modules/stockfish/", import.meta.url);
const to = new URL("../public/engine/", import.meta.url);
mkdirSync(to, { recursive: true });
for (const name of ["stockfish-19-lite-single.js", "stockfish-19-lite-single.wasm"]) {
  copyFileSync(new URL(`bin/${name}`, from), new URL(name, to));
}
copyFileSync(new URL("Copying.txt", from), new URL("Copying.txt", to));
