import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const [wasm, directory, mode] = process.argv.slice(2);
assert.match(mode, /^[0-3]$/);
const module = await WebAssembly.compile(readFileSync(wasm));
assert.equal(WebAssembly.Module.imports(module).length, 0);
const { exports: verifier } = await WebAssembly.instantiate(module);
const key = readFileSync(join(directory, "application.id"));
const proof = readFileSync(join(directory, "proof.seal"));
const publicBytes = readFileSync(join(directory, "public.bin"));
assert.equal(key.length, 32);
// Bare Seal sample target: 285,000 bytes. The wire limit is 300,000 bytes.
assert(proof.length <= 285_000);
const expected = Buffer.concat([
  Buffer.from([Number(mode), 0, 0, 0, 0, 0]), // mode, SHA-256, LE32 exit code
  createHash("sha256").update(publicBytes).digest(),
  readFileSync(join(directory, "elf.sha256")),
]);
assert.equal(expected.length, 70);

function verify(bytes) {
  const input = verifier.seal_input(bytes.length, publicBytes.length);
  assert(input > 0);
  const memory = new Uint8Array(verifier.memory.buffer);
  memory.set(key, input);
  memory.set(bytes, input + key.length);
  memory.set(publicBytes, input + key.length + bytes.length);
  assert.equal(verifier.seal_verify(1), 1, `WASM verifier error ${verifier.seal_last_error()}`);
  const pointer = verifier.seal_result();
  assert(pointer > 0);
  assert.deepEqual(Buffer.from(verifier.memory.buffer, pointer, 70), expected);
}

verify(proof);
if (mode === "0") verify(readFileSync(join(directory, "proof.receipt")));
console.log(`verified ${directory} (${proof.length} bare Seal bytes)`);
