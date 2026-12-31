#!/usr/bin/env node
/** Standalone strict MVP + fixed-width SIMD128 bytecode, section, import, and export verifier.
 * Requires zero Rust toolchain — safe to run in CI and unit tests against the committed .wasm binary.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const EXPECTED_EXPORTS = [
  "abi_version:function",
  "arena_base:function",
  "attn_head_f32_simd:function",
  "gemm_f32_4x8:function",
  "vocode_harmonic_chunk:function",
  "vocode_noise_chunk:function",
];

/**
 * Verify a linked .wasm binary strictly adheres to:
 * - Only `env.memory` imported (non-shared linear memory)
 * - Exact expected exports & ABI version 3 & valid 32B-aligned arena_base
 * - No Start section (8), no DataCount section (12)
 * - Allow-list ONLY MVP scalar opcodes (excluding memory.grow 0x40) + fixed-width SIMD128 (0xfd, sub < 256)
 */
export function verifyLinkedWasmBytes(bytes) {
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  const exports = WebAssembly.Module.exports(mod).map((e) => `${e.name}:${e.kind}`).sort();

  if (imports.length !== 1 || imports[0].module !== "env" || imports[0].name !== "memory" || imports[0].kind !== "memory") {
    throw new Error(`Unexpected WASM imports: ${JSON.stringify(imports)}`);
  }
  if (JSON.stringify(exports) !== JSON.stringify(EXPECTED_EXPORTS)) {
    throw new Error(`Unexpected WASM exports: got ${JSON.stringify(exports)}, expected ${JSON.stringify(EXPECTED_EXPORTS)}`);
  }

  const mem = new WebAssembly.Memory({ initial: 1, maximum: 1 });
  const inst = new WebAssembly.Instance(mod, { env: { memory: mem } });
  if (inst.exports.abi_version() !== 3) throw new Error(`Unexpected abi_version: ${inst.exports.abi_version()}`);
  const base = inst.exports.arena_base();
  if (!(base >= 4096 && base <= 16384 && (base & 31) === 0)) {
    throw new Error(`Unexpected arena_base: ${base}`);
  }

  let off = 8;
  const uleb = () => {
    let v = 0, shift = 0;
    for (;;) {
      const b = bytes[off++];
      v |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return v >>> 0;
      shift += 7;
    }
  };
  const sleb = () => {
    let v = 0, shift = 0, b;
    do { b = bytes[off++]; v |= (b & 0x7f) << shift; shift += 7; } while (b & 0x80);
    return v;
  };
  const readName = () => {
    const n = uleb();
    const s = Buffer.from(bytes.subarray(off, off + n)).toString("utf8");
    off += n;
    return s;
  };

  let seenSimdMul = false, seenSimdAdd = false, funcCount = 0;
  while (off < bytes.length) {
    const id = bytes[off++];
    const len = uleb();
    const secEnd = off + len;
    if (id === 8) throw new Error("Forbidden Start section (8) in linked WASM");
    if (id === 12) throw new Error("Forbidden DataCount section (12 / bulk-memory) in linked WASM");

    // Section 2: Import — inspect memory limits & reject shared memory flag (bit 1)
    if (id === 2) {
      const count = uleb();
      if (count !== 1) throw new Error(`Expected 1 import in section 2, got ${count}`);
      const modName = readName();
      const fieldName = readName();
      const kind = bytes[off++];
      if (modName !== "env" || fieldName !== "memory" || kind !== 0x02) {
        throw new Error(`Unexpected import in section 2: ${modName}.${fieldName} kind=${kind}`);
      }
      const flags = uleb();
      if (flags & 0x02) throw new Error("Forbidden shared memory import (threads) in linked WASM");
      if (flags & ~0x01) throw new Error(`Unexpected memory import limits flags: 0x${flags.toString(16)}`);
      uleb(); // min pages
      if (flags & 0x01) uleb(); // max pages
    }

    // Section 10: Code — strict allow-list walker (rejects any unknown/post-MVP opcode by default!)
    if (id === 10) {
      funcCount = uleb();
      for (let f = 0; f < funcCount; f++) {
        const bodyLen = uleb();
        const bodyEnd = off + bodyLen;
        const localGroups = uleb();
        for (let g = 0; g < localGroups; g++) { uleb(); off++; }
        while (off < bodyEnd) {
          const op = bytes[off++];
          // Strict MVP allow-list (excluding memory.grow 0x40) + fixed-width SIMD128 (0xfd, sub < 256)
          if (op === 0x00 || op === 0x01 || op === 0x05 || op === 0x0b || op === 0x0f || op === 0x1a || op === 0x1b) {
            // 0-immediate MVP control / parametric
          } else if (op === 0x02 || op === 0x03 || op === 0x04) {
            sleb(); // block / loop / if blocktype
          } else if (op === 0x0c || op === 0x0d || op === 0x10 || (op >= 0x20 && op <= 0x24)) {
            uleb(); // br / br_if / call / local.* / global.*
          } else if (op === 0x0e) {
            const n = uleb();
            for (let i = 0; i <= n; i++) uleb(); // br_table
          } else if (op === 0x11) {
            uleb(); uleb(); // call_indirect (typeidx, tableidx)
          } else if (op >= 0x28 && op <= 0x3e) {
            uleb(); uleb(); // scalar load/store memarg (align, offset)
          } else if (op === 0x3f) {
            uleb(); // memory.size (0x40 memory.grow deliberately excluded!)
          } else if (op === 0x41 || op === 0x42) {
            sleb(); // i32.const / i64.const
          } else if (op === 0x43) {
            off += 4; // f32.const
          } else if (op === 0x44) {
            off += 8; // f64.const
          } else if (op >= 0x45 && op <= 0xbf) {
            // MVP numeric ops (0 immediates; sign-ext 0xc0..0xc4 deliberately excluded!)
          } else if (op === 0xfd) {
            const sub = uleb();
            if (sub >= 256) throw new Error(`Forbidden relaxed-SIMD opcode 0xfd ${sub} in linked WASM`);
            if (sub === 228) seenSimdAdd = true;
            if (sub === 230) seenSimdMul = true;
            if ((sub >= 0 && sub <= 11) || sub === 92 || sub === 93) {
              uleb(); uleb(); // v128 load/store/splat memarg
            } else if (sub === 12 || sub === 13) {
              off += 16; // v128.const / i8x16.shuffle
            } else if (sub >= 21 && sub <= 34) {
              off += 1; // extract_lane / replace_lane
            } else if (sub >= 84 && sub <= 91) {
              uleb(); uleb(); off += 1; // v128.load/store_lane
            }
          } else {
            throw new Error(`Forbidden or non-MVP opcode 0x${op.toString(16)} in linked WASM func ${f}`);
          }
        }
        if (off !== bodyEnd) throw new Error(`WASM bytecode walk desync in func ${f}: ${off} !== ${bodyEnd}`);
      }
    }
    off = secEnd;
  }
  if (funcCount < 1 || !seenSimdMul || !seenSimdAdd) {
    throw new Error(`Expected linked WASM to contain f32x4.mul/add (funcs=${funcCount}, mul=${seenSimdMul}, add=${seenSimdAdd})`);
  }
  return { imports, exports, base, funcCount };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const target = process.argv[2] || path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../js/tiny-voca-simd.wasm");
  const bytes = fs.readFileSync(target);
  const info = verifyLinkedWasmBytes(bytes);
  console.log(`WASM OPCODE/ABI VERIFY OK: ${path.basename(target)} (${bytes.length} B, funcs=${info.funcCount}, arena_base=${info.base})`);
}
