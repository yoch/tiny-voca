#!/usr/bin/env node
/** Reproducible build + ABI/digest verification for wasm/ -> js/tiny-voca-simd.wasm.
 * Usage:
 *   node wasm/build.mjs          # build, verify imports/exports/MVP+SIMD128, copy to js/ & sync web/lib/
 *   node wasm/build.mjs --check  # rebuild and verify byte-identical digest to committed js/tiny-voca-simd.wasm
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { verifyLinkedWasmBytes } from "./verify_wasm.mjs";

const WASM_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(WASM_DIR, "..");
const ARTIFACT = path.join(WASM_DIR, "target/wasm32-unknown-unknown/release/tiny_voca_simd.wasm");
const DEST = path.join(ROOT, "js/tiny-voca-simd.wasm");
const CHECK_ONLY = process.argv.includes("--check");

execFileSync("cargo", ["build", "--locked", "--release", "--target", "wasm32-unknown-unknown"], {
  cwd: WASM_DIR,
  stdio: "inherit",
});

const built = fs.readFileSync(ARTIFACT);
const { imports, exports } = verifyLinkedWasmBytes(built);

const sha = crypto.createHash("sha256").update(built).digest("hex");
const gzBytes = zlib.gzipSync(built, { level: 9 }).length;

if (CHECK_ONLY) {
  if (!fs.existsSync(DEST)) throw new Error(`Missing committed WASM: ${DEST}`);
  const cur = fs.readFileSync(DEST);
  const curSha = crypto.createHash("sha256").update(cur).digest("hex");
  if (curSha !== sha) {
    throw new Error(`WASM digest mismatch! committed=${curSha} vs built=${sha}`);
  }
  console.log(`WASM CHECK OK: ${built.length} bytes (${gzBytes} B gzip) sha256=${sha.slice(0, 16)}`);
} else {
  fs.writeFileSync(DEST, built);
  execFileSync("node", [path.join(ROOT, "scripts/sync_web_lib.mjs")], { cwd: ROOT, stdio: "inherit" });
  console.log(`BUILT & SYNCED: ${DEST} (${built.length} bytes, ${gzBytes} B gzip, sha256=${sha.slice(0, 16)})`);
  console.log(`  imports=${JSON.stringify(imports)} exports=${JSON.stringify(exports)}`);
}
