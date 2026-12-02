import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const [wasm, directory, mode] = process.argv.slice(2);
const module = await WebAssembly.compile(readFileSync(wasm));
assert.equal(WebAssembly.Module.imports(module).length, 0);
const { exports: verifier } = await WebAssembly.instantiate(module);
const key = readFileSync(join(directory, "application.id"));
const proof = readFileSync(join(directory, "proof.seal"));
const publicBytes = readFileSync(join(directory, "public.bin"));
assert.equal(key.length, 32);
// Test-guest regression target. The bare Seal wire limit is 300,000 bytes.
assert(proof.length <= 285_000);
const input = verifier.seal_input(proof.length, publicBytes.length);
assert(input > 0);
const memory = new Uint8Array(verifier.memory.buffer);
memory.set(key, input);
memory.set(proof, input + key.length);
memory.set(publicBytes, input + key.length + proof.length);
assert.equal(verifier.seal_verify(1), 1, `WASM verifier error ${verifier.seal_last_error()}`);
const result = new DataView(verifier.memory.buffer, verifier.seal_result(), 70);
if (mode !== undefined) assert.equal(result.getUint8(0), Number(mode));
assert.equal(result.getUint32(2, true), 0);
console.log(`verified ${directory} (${proof.length} bytes)`);
