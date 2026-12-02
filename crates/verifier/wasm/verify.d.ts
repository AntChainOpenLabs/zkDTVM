export interface SealVerifierExports {
  memory: WebAssembly.Memory;
  seal_input(proof_len: number, public_len: number): number;
  seal_verify(check_public: 0 | 1): 0 | 1;
  seal_result(): number;
  seal_last_error(): 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
}
