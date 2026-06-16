# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

The search runs on an **NVIDIA GPU** via a CUDA kernel linked into the Go binary
with cgo, so the build is driven by `make` (nvcc + cgo), not plain `go build`.

```bash
# Build (nvcc compiles the kernel -> static lib -> cgo links the Go binary)
make                       # produces ./bitcoin_finder (a Linux ELF binary)
make CUDA_ARCH=sm_75       # override GPU arch (default sm_86 = RTX 3050)

# Run (from project root; reads data/ relative to the cwd)
./bitcoin_finder

# Tests (must build the GPU lib first; `make test` does both)
make test
CGO_ENABLED=1 go test -count=1 -run TestName .   # single test, uncached

# Clean build artifacts
make clean
```

Building requires `nvcc` (CUDA toolkit), a native Linux Go toolchain, and gcc.
`CGO_ENABLED=1` is required. `go test`'s result cache does **not** track the cgo
static library, so after recompiling the kernel use `-count=1` to force re-runs.

The program must be run from the project root directory, as it opens data files
relative to the working directory (`data/hash160s.json`, `data/ranges.json`,
optionally `data/wallets.json`).

**Build environment note (WSL):** the GPU is reachable from WSL through the WSL
CUDA driver, so build and run the Linux binary inside WSL. The Windows `go.exe`
(under `/mnt/c/Program Files/Go`) fails on the Linux filesystem with `RLock
go.mod: Incorrect function`; use a native Linux Go (e.g. `mise install go@1.22`).
Cross-compiling the CUDA+cgo binary to a Windows `.exe` from WSL is impractical,
so the committed `bitcoin_finder.exe` (the old CPU-only Windows build) is stale.

## Purpose

This is a CLI tool for participating in the **Bitcoin Puzzle challenges** (the well-known 1000 BTC / 32 BTC puzzle transactions, where keys for puzzles 1–160 are deliberately constrained to known ranges and solving them is the intended goal). The 160 wallets and their key ranges in `data/` correspond to these puzzle entries.

**This code exists solely for the puzzle challenge. It must never be adapted or used to attack regular wallets that don't belong to the puzzle.**

## Architecture

The tool searches private keys within a puzzle's defined range to find the key matching the target puzzle wallet's Hash160 (RIPEMD-160 of SHA-256 of the compressed public key).

### Flow

1. `main.go` — entry point: loads data, prompts for wallet number (1–160), resolves the target Hash160 and key range, then calls `searchForPrivateKey`.
2. `search.go` — GPU search driver. Generates the random per-lane seeds, drives the CUDA kernel in batches of `stepsPerLaunch` keys, logs throughput every 10 seconds, and on match writes the private key to `found_key_<hash160prefix>.txt`. See **Search algorithm** below.
3. `gpu.go` — cgo bindings to the CUDA library (`gpu/secp256k1_gpu.{h,cu}`): device detection, the search lifecycle (`gpuSearchInit`/`run`/`free`), and `gpuHash160Batch` (used only by the correctness test).
4. `gpu/secp256k1_gpu.cu` — the CUDA kernel: 256-bit field arithmetic mod p (64-bit limbs + `__int128`), Jacobian EC point add/double + base-point scalar mult, SHA-256 and RIPEMD-160, plus the seed/step/hash kernels. `gpu/secp256k1_gpu.h` is the `extern "C"` interface.
5. `bitcoin.go` — CPU **reference** primitives used to validate the GPU: `privateKeyToHash160` (`btcsuite/btcd` secp256k1 + `btcutil.Hash160`) and `privateKeyToAddress` (unused).
6. `data.go` — data loading: reads `data/hash160s.json` as the primary source; falls back to `data/wallets.json` (address strings) but conversion is not implemented.
7. `models.go` — JSON structs (`WalletData`, `RangeData`, `Range`, `Hash160Data`).
8. `colors.go` — ANSI terminal color constants.

### Data files (`data/`)

- `hash160s.json` — array of hex-encoded Hash160 values, one per wallet (preferred input)
- `wallets.json` — array of Bitcoin mainnet addresses (used only if `hash160s.json` is absent; conversion path is a stub)
- `ranges.json` — array of `{min, max, status}` objects with 0x-prefixed hex bounds; index aligns 1-to-1 with `hash160s.json`

### `temp/hash160_generator.go`

A standalone utility (its own `main` package) that converts `data/wallets.json` → `data/hash160s.json`. Run it from the `temp/` directory; it resolves paths relative to its parent directory.

### Search algorithm (GPU)

The whole hot loop runs on the GPU (~80 Mkeys/s on an RTX 3050). It uses the same
incremental design as the old CPU engine, now massively parallel:

- **Lanes.** `searchForPrivateKey` (`search.go`) picks ~`targetLanes` (1M, rounded to
  `gpuSearchLaneMultiple()`) independent lanes. Each lane gets a uniformly-random
  start key in `[minKey, maxKey]` and walks forward (`key += 1` per step). Random
  starts make each run sample different regions of the range.
- **Incremental point addition.** `gpu_search_init` seeds one Jacobian point per lane
  with a full base-point scalar multiplication (`k_seed`). After that, each step adds
  `G` to every lane with one mixed EC addition (`point_add_affine`) — no scalar mult
  in the hot loop.
- **Batched (Montgomery) inversion.** Each GPU thread owns `LANES_PER_THREAD` (16) lanes
  and converts them to affine with a single field inversion (`fe_inv`, Fermat
  `a^(p-2)`) amortized across its lanes — the inversion is the dominant cost, so this
  constant is the main throughput knob. The `k_step` kernel then hashes each lane
  (SHA-256 → RIPEMD-160) and compares to the target; on match it `atomicCAS`-claims
  the result and records `seed[lane] + step` as the private key.
- **Host loop.** `gpu_search_run` advances every lane by `stepsPerLaunch` keys per
  synchronous launch; persistent point state lives in device memory across launches so
  Go can report progress and check for a match between batches.
- Lanes may walk past `maxKey` on huge ranges; harmless, since only the in-range key
  produces the target hash160. (No per-lane max bound, unlike the old CPU `maxTick`.)

**Correctness is verified by `gpu_test.go`**: `TestGPUHash160MatchesReference` asserts
the GPU field/curve/hash pipeline yields byte-identical hash160s to the CPU reference
`privateKeyToHash160` across fixed + random keys, and `TestGPUSearchFindsKey` drives the
full kernel against a known key. `search_test.go`'s `TestGeneratorHash160` anchors the
reference itself. Silent math bugs produce wrong hashes, not crashes, so run `make test`
(with `-count=1`) after any change to the kernel's field/curve/hash math.

### Other design notes

- `walletNum` input is 1-indexed; it's converted to 0-indexed before array access.
- Field elements are four little-endian 64-bit limbs kept fully reduced in `[0, p)`;
  reduction uses `2^256 ≡ 2^32 + 977 (mod p)`. `__int128` intermediates are available in
  device code on this toolkit (CUDA 11.5, `sm_86`).
