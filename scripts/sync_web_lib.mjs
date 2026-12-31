#!/usr/bin/env node
/** Synchronize or verify byte-exact parity between `js/` and `web/public/vocafr/lib/`.
 * Usage:
 *   node scripts/sync_web_lib.mjs          # sync js/ -> web/public/vocafr/lib/
 *   node scripts/sync_web_lib.mjs --check  # exit 1 if any file differs or is missing
 */
import fs from "fs";
import path from "path";
import crypto from "crypto";
import { fileURLToPath } from "url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SRC_DIR = path.join(ROOT, "js");
const DST_DIR = path.join(ROOT, "web/public/vocafr/lib");
const SYNC_FILES = ["tiny-voca.js", "g2p_fr.js", "kernels.js", "simd.js", "tiny-voca-simd.wasm"];

const checkOnly = process.argv.includes("--check");
const sha256 = (buf) => crypto.createHash("sha256").update(buf).digest("hex").slice(0, 12);

let mismatches = 0;
for (const name of SYNC_FILES) {
  const src = path.join(SRC_DIR, name);
  const dst = path.join(DST_DIR, name);
  if (!fs.existsSync(src)) {
    console.error(`MISSING source: ${src}`);
    mismatches++;
    continue;
  }
  const sBuf = fs.readFileSync(src);
  const dBuf = fs.existsSync(dst) ? fs.readFileSync(dst) : null;
  const same = dBuf !== null && Buffer.compare(sBuf, dBuf) === 0;
  if (checkOnly) {
    if (!same) {
      console.error(`DRIFT: ${name} (js=${sha256(sBuf)} vs lib=${dBuf ? sha256(dBuf) : "MISSING"})`);
      mismatches++;
    } else {
      console.log(`OK: ${name} (${sha256(sBuf)}, ${sBuf.length} bytes)`);
    }
  } else {
    fs.mkdirSync(DST_DIR, { recursive: true });
    if (!same) {
      fs.writeFileSync(dst, sBuf);
      console.log(`SYNCED: ${name} (${sha256(sBuf)}, ${sBuf.length} bytes)`);
    } else {
      console.log(`UP-TO-DATE: ${name} (${sha256(sBuf)})`);
    }
  }
}

if (checkOnly && mismatches > 0) {
  console.error(`sync_web_lib --check FAILED (${mismatches} drift/missing file(s))`);
  process.exit(1);
}
