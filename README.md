# WBMC: Bounded Model Checking of WebAssembly Programs

## Environment

- Platform: Linux x86-64.
- Build: Rust/Cargo 1.96.1.
- Verification: ESBMC 8.5.0 with Z3 4.8.12; `esbmc` on `PATH`.
- Replay: Wasmtime 8.0.1; `wasmtime` on `PATH`.

## Build

```bash
CARGO_TARGET_DIR=output/cargo-target cargo build --release --locked --bins
export PATH="$PWD/output/cargo-target/release:$PATH"
```

## Run

```bash
wbmc wasm/logicbomb/addint_to_l1.wasm --opt scalar --property unreach-call
```

## Replay

```bash
counterexample-replay wasm/logicbomb/addint_to_l1.wasm --log path/to/addint_to_l1.log
```

## Options

- `--opt`: `base`, `dataflow`, `region`, `scalar`.
- `--property`: `unreach-call`, `memsafety`, `memcleanup`.
