# GPU Throughput Improvement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aumentar o throughput (Mkeys/s) do kernel de busca GPU sem mudar a estratégia de busca, via inversão modular por addition-chain + redesign para coordenadas afins, seguido de tuning de ocupação.

**Architecture:** A busca varre chaves privadas num range conhecido até bater o `hash160` alvo. O custo dominante por passo é a inversão modular, amortizada em `LANES_PER_THREAD` lanes via Montgomery batch inversion. Trocamos o `fe_inv` ingênuo (Fermat, ~250 mults) pela cadeia de adição do libsecp256k1 (~15 mults) e redesenhamos o passo para coordenadas afins, onde uma única batch-inversion serve a soma `+G` *e* a extração de coordenadas para o hash. Por fim, varremos `LANES_PER_THREAD`/`THREADS_PER_BLOCK` empiricamente.

**Tech Stack:** CUDA (nvcc), Go + cgo, `btcsuite/btcd` (referência CPU), `make`.

## Global Constraints

- Build via `make` (nvcc compila o kernel → lib estática → cgo linka o binário Go). `CGO_ENABLED=1` obrigatório.
- O cache de resultados do `go test` **não** rastreia a lib cgo estática. Após recompilar o kernel, **sempre** usar `-count=1`. As tarefas usam `make clean && make` antes de `go test -count=1` para forçar recompilação da lib + re-run não-cacheado.
- Os testes pulam (`t.Skip`) se não houver GPU CUDA. Toda verificação assume GPU disponível.
- Field elements são quatro limbs de 64 bits little-endian, mantidos reduzidos em `[0, p)`, `p = 2^256 - 2^32 - 977`.
- Este código existe **apenas** para o desafio dos puzzles. Não adaptar para atacar carteiras regulares.
- Trabalho no branch `gpu-throughput`.

---

### Task 1: Harness de medição de throughput (instrumento + baseline)

Antes de mexer na matemática, criar um benchmark repetível de Mkeys/s para medir baseline e cada ganho. Não altera código de produção.

**Files:**
- Create: `bench_test.go`

**Interfaces:**
- Consumes: `gpuDeviceCount()`, `gpuSearchLaneMultiple()`, `gpuSearchInit(target []byte, seedsBE []byte, nLanes int) (*gpuSearch, error)`, `(*gpuSearch).run(steps uint64) (bool, []byte, error)`, `(*gpuSearch).free()` (todos já existentes em `gpu.go`).
- Produces: `BenchmarkGPUSearchThroughput` — benchmark que reporta a métrica `Mkeys/s`.

- [ ] **Step 1: Escrever o benchmark**

Create `bench_test.go`:

```go
package main

import (
	"crypto/rand"
	"testing"
)

// BenchmarkGPUSearchThroughput mede Mkeys/s dirigindo gpu_search_run sobre um
// alvo inalcançável (hash160 todo-zero), isolando o custo do kernel de passo.
// Reporta a métrica custom "Mkeys/s". Repetível para comparar antes/depois das
// otimizações. Pula se não houver GPU.
func BenchmarkGPUSearchThroughput(b *testing.B) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		b.Skipf("no CUDA device available: %v", err)
	}

	target := make([]byte, 20) // todo-zero: nunca casa, o loop nunca sai cedo

	mult := gpuSearchLaneMultiple()
	nLanes := (1 << 20 / mult) * mult
	if nLanes < mult {
		nLanes = mult
	}

	seeds := make([]byte, nLanes*32)
	rand.Read(seeds)
	for i := 0; i < nLanes; i++ {
		seeds[i*32] &= 0x7f // mantém abaixo da ordem da curva
		seeds[i*32+31] |= 1 // evita seed zero (ponto no infinito)
	}

	s, err := gpuSearchInit(target, seeds, nLanes)
	if err != nil {
		b.Fatalf("gpuSearchInit: %v", err)
	}
	defer s.free()

	const steps = 256
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, _, err := s.run(steps); err != nil {
			b.Fatalf("run: %v", err)
		}
	}
	b.StopTimer()

	totalKeys := float64(b.N) * float64(nLanes) * float64(steps)
	b.ReportMetric(totalKeys/b.Elapsed().Seconds()/1e6, "Mkeys/s")
}
```

- [ ] **Step 2: Buildar a lib e rodar o benchmark para registrar o baseline**

Run:
```bash
make clean && make
CGO_ENABLED=1 go test -count=1 -run '^$' -bench BenchmarkGPUSearchThroughput -benchtime=5s .
```
Expected: imprime uma linha com `Mkeys/s` (ex.: `BenchmarkGPUSearchThroughput-8   ...   80.xx Mkeys/s`). Anotar esse número como **baseline**.

- [ ] **Step 3: Commit**

```bash
git add bench_test.go
git commit -m "test: add GPU search throughput benchmark"
```

---

### Task 2: Inversão modular por addition-chain (+ teste direto)

Substitui `fe_inv` (Fermat, ~256 quadrados + ~250 mults) pela cadeia de adição canônica do libsecp256k1 (~255 quadrados + ~15 mults). Expõe um hook de teste `gpu_fe_inv_batch` para um red-green localizado, comparando contra `big.Int.ModInverse` na CPU.

**Files:**
- Modify: `gpu/secp256k1_gpu.cu` — reescrever `fe_inv` (linhas 177-200); adicionar kernel `k_fe_inv_batch` e `extern "C" gpu_fe_inv_batch` (junto aos outros wrappers, perto da linha 676).
- Modify: `gpu/secp256k1_gpu.h` — declarar `gpu_fe_inv_batch`.
- Modify: `gpu.go` — adicionar binding `gpuFeInvBatch`.
- Create: `fe_inv_test.go`

**Interfaces:**
- Consumes: `fe_mul`, `fe_sqr`, `fe_copy`, `fe`, `fe_to_bytes_be` (existentes em `secp256k1_gpu.cu`).
- Produces:
  - C: `int gpu_fe_inv_batch(const unsigned char *in, int n, unsigned char *out);` — `in`/`out` são `n*32` bytes big-endian; cada elemento de saída é o inverso modular do de entrada (inverso de 0 := 0).
  - Go: `func gpuFeInvBatch(elems [][]byte) ([][]byte, error)`.

- [ ] **Step 1: Escrever o teste que falha**

Create `fe_inv_test.go`:

```go
package main

import (
	"bytes"
	"crypto/rand"
	"math/big"
	"testing"
)

// secp256k1 field prime p = 2^256 - 2^32 - 977.
var fieldP, _ = new(big.Int).SetString(
	"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16)

// TestGPUFieldInverseMatchesReference verifica que o fe_inv da GPU (addition
// chain) bate com big.Int.ModInverse mod p em elementos fixos + aleatórios.
func TestGPUFieldInverseMatchesReference(t *testing.T) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		t.Skipf("no CUDA device available: %v", err)
	}

	elems := []*big.Int{
		big.NewInt(1), big.NewInt(2), big.NewInt(3),
		new(big.Int).Sub(fieldP, big.NewInt(1)), // p-1
		new(big.Int).Sub(fieldP, big.NewInt(2)), // p-2
	}
	for i := 0; i < 256; i++ {
		b := make([]byte, 32)
		rand.Read(b)
		v := new(big.Int).SetBytes(b)
		v.Mod(v, fieldP)
		if v.Sign() == 0 {
			v.SetInt64(1)
		}
		elems = append(elems, v)
	}

	in := make([][]byte, len(elems))
	for i, v := range elems {
		b := make([]byte, 32)
		v.FillBytes(b) // big-endian, zero-padded a 32 bytes
		in[i] = b
	}

	got, err := gpuFeInvBatch(in)
	if err != nil {
		t.Fatalf("gpuFeInvBatch: %v", err)
	}

	for i, v := range elems {
		want := new(big.Int).ModInverse(v, fieldP)
		wb := make([]byte, 32)
		want.FillBytes(wb)
		if !bytes.Equal(got[i], wb) {
			t.Errorf("inv(%x):\n  gpu  %x\n  want %x", in[i], got[i], wb)
		}
	}
}
```

- [ ] **Step 2: Rodar o teste para confirmar que falha**

Run:
```bash
CGO_ENABLED=1 go test -count=1 -run TestGPUFieldInverseMatchesReference .
```
Expected: FAIL na compilação — `undefined: gpuFeInvBatch` (binding ainda não existe).

- [ ] **Step 3: Reescrever `fe_inv` com a cadeia de adição**

Em `gpu/secp256k1_gpu.cu`, substituir a função `fe_inv` inteira (linhas 177-200) por:

```c
// Modular inverse via the libsecp256k1 addition chain for p-2.
// (p-2) has runs of 1-bits of lengths {1, 2, 22, 223}. ~255 squarings + 15 muls.
// fe_mul/fe_sqr read both operands fully before writing the result, so in-place
// output (output aliasing an input) is safe.
__device__ void fe_inv(const fe *a, fe *r) {
    fe x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t1, t;

    fe_sqr(a, &t);            fe_mul(&t, a, &x2);     // x2  = a^(2^2 - 1)
    fe_sqr(&x2, &t);          fe_mul(&t, a, &x3);     // x3  = a^(2^3 - 1)

    fe_copy(&t, &x3);
    for (int i = 0; i < 3; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x3, &x6);                             // x6  = a^(2^6 - 1)

    fe_copy(&t, &x6);
    for (int i = 0; i < 3; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x3, &x9);                             // x9  = a^(2^9 - 1)

    fe_copy(&t, &x9);
    for (int i = 0; i < 2; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x2, &x11);                            // x11 = a^(2^11 - 1)

    fe_copy(&t, &x11);
    for (int i = 0; i < 11; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x11, &x22);                           // x22 = a^(2^22 - 1)

    fe_copy(&t, &x22);
    for (int i = 0; i < 22; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x22, &x44);                           // x44 = a^(2^44 - 1)

    fe_copy(&t, &x44);
    for (int i = 0; i < 44; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x44, &x88);                           // x88 = a^(2^88 - 1)

    fe_copy(&t, &x88);
    for (int i = 0; i < 88; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x88, &x176);                          // x176 = a^(2^176 - 1)

    fe_copy(&t, &x176);
    for (int i = 0; i < 44; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x44, &x220);                          // x220 = a^(2^220 - 1)

    fe_copy(&t, &x220);
    for (int i = 0; i < 3; i++) fe_sqr(&t, &t);
    fe_mul(&t, &x3, &x223);                           // x223 = a^(2^223 - 1)

    fe_copy(&t1, &x223);
    for (int i = 0; i < 23; i++) fe_sqr(&t1, &t1);
    fe_mul(&t1, &x22, &t1);
    for (int i = 0; i < 5; i++) fe_sqr(&t1, &t1);
    fe_mul(&t1, a, &t1);
    for (int i = 0; i < 3; i++) fe_sqr(&t1, &t1);
    fe_mul(&t1, &x2, &t1);
    for (int i = 0; i < 2; i++) fe_sqr(&t1, &t1);
    fe_mul(&t1, a, r);
}
```

(Nota: `fe_sqr(&t, &t)` é seguro — `fe_sqr` chama `fe_mul(a,a,r)` que copia os operandos para `t[8]` antes de escrever `r`.)

- [ ] **Step 4: Adicionar o kernel e o wrapper `extern "C"`**

Em `gpu/secp256k1_gpu.cu`, logo após o kernel `k_hash160_batch` (por volta da linha 537), adicionar:

```c
// One thread per element: r = a^(-1) mod p. in/out are n big-endian 32-byte fes.
// Test helper for the addition-chain inverse. Inverse of 0 is defined as 0.
__global__ void k_fe_inv_batch(const uint8_t *in, int n, uint8_t *out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t *eb = in + idx * 32;
    fe a;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // big-endian bytes -> little-endian limbs
        uint64_t limb = 0;
#pragma unroll
        for (int b = 0; b < 8; b++) limb = (limb << 8) | eb[(3 - i) * 8 + b];
        a.v[i] = limb;
    }
    fe r;
    fe_inv(&a, &r);
    fe_to_bytes_be(&r, out + idx * 32);
}
```

E junto aos outros `extern "C"` (por volta da linha 676, perto de `gpu_hash160_batch`), adicionar:

```c
extern "C" int gpu_fe_inv_batch(const uint8_t *in, int n, uint8_t *out) {
    uint8_t *d_in = nullptr, *d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_in, (size_t)n * 32)) != cudaSuccess) return -(int)e;
    if ((e = cudaMalloc(&d_out, (size_t)n * 32)) != cudaSuccess) { cudaFree(d_in); return -(int)e; }
    cudaMemcpy(d_in, in, (size_t)n * 32, cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    k_fe_inv_batch<<<blocks, 256>>>(d_in, n, d_out);
    e = cudaDeviceSynchronize();
    if (e == cudaSuccess) cudaMemcpy(out, d_out, (size_t)n * 32, cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_out);
    return e == cudaSuccess ? 0 : -(int)e;
}
```

- [ ] **Step 5: Declarar no header**

Em `gpu/secp256k1_gpu.h`, antes da linha 23 (`typedef struct GpuSearchCtx ...`), adicionar:

```c
/*
 * Computes a^(-1) mod p for n field elements on the GPU (addition-chain inverse).
 * in/out: n * 32 bytes each, big-endian. Inverse of 0 is defined as 0.
 * Returns 0 on success, negative CUDA error code on failure. For testing.
 */
int gpu_fe_inv_batch(const unsigned char *in, int n, unsigned char *out);
```

- [ ] **Step 6: Adicionar o binding Go**

Em `gpu.go`, após `gpuHash160Batch` (linha 68), adicionar:

```go
// gpuFeInvBatch computes the modular inverse (mod p) of each 32-byte big-endian
// field element on the GPU. Used by the addition-chain inverse correctness test.
func gpuFeInvBatch(elems [][]byte) ([][]byte, error) {
	n := len(elems)
	if n == 0 {
		return nil, nil
	}
	flat := make([]byte, n*32)
	for i, e := range elems {
		copy(flat[i*32+32-len(e):(i+1)*32], e)
	}
	out := make([]byte, n*32)
	rc := int(C.gpu_fe_inv_batch(
		(*C.uchar)(unsafe.Pointer(&flat[0])),
		C.int(n),
		(*C.uchar)(unsafe.Pointer(&out[0]))))
	if rc != 0 {
		return nil, fmt.Errorf("gpu_fe_inv_batch failed (code %d)", -rc)
	}
	result := make([][]byte, n)
	for i := range result {
		result[i] = out[i*32 : (i+1)*32]
	}
	return result, nil
}
```

- [ ] **Step 7: Rebuildar e rodar o teste do inverso (deve passar)**

Run:
```bash
make clean && make
CGO_ENABLED=1 go test -count=1 -run TestGPUFieldInverseMatchesReference .
```
Expected: PASS.

- [ ] **Step 8: Rodar a suíte inteira (regressão do pipeline hash160)**

Run:
```bash
CGO_ENABLED=1 go test -count=1 .
```
Expected: PASS em `TestGPUHash160MatchesReference`, `TestGPUSearchFindsKey`, `TestGPUFieldInverseMatchesReference` e `TestGeneratorHash160`. (`k_hash160_batch` usa o novo `fe_inv`, então isso confirma a cadeia ponta-a-ponta.)

- [ ] **Step 9: Commit**

```bash
git add gpu/secp256k1_gpu.cu gpu/secp256k1_gpu.h gpu.go fe_inv_test.go
git commit -m "perf: replace Fermat inverse with libsecp256k1 addition chain"
```

---

### Task 3: Redesign para coordenadas afins no kernel de passo

Troca o armazenamento das lanes de Jacobiano `(X,Y,Z)` para afim `(x,y)`. No passo, uma única batch-inversion de `(xⱼ − x_G)` faz a soma `+G` *e* fornece as coordenadas afins para o hash, eliminando a soma Jacobiana + a inversão separada. Semântica idêntica: no passo `s`, a lane representa a chave `seed + step_base + s`.

**Files:**
- Modify: `gpu/secp256k1_gpu.cu` — adicionar `struct AffinePoint` e helper `to_affine`; reescrever `k_seed` (linhas 540-544) e `k_step` (linhas 554-629); trocar o tipo de `GpuSearchCtx::d_pts` e os usos em `gpu_search_init`/`gpu_search_run`/`gpu_search_free` (linhas 637-758).

**Interfaces:**
- Consumes: `fe`, `fe_sub`, `fe_mul`, `fe_sqr`, `fe_copy`, `fe_set_u64`, `fe_is_zero`, `fe_inv` (addition chain da Task 2), `scalar_mul_base`, `hash160_from_affine`, `GX`/`GY`, `d_found_flag`, `d_found_key`, `LANES_PER_THREAD`, `THREADS_PER_BLOCK`.
- Produces: representação interna afim das lanes. Interface `extern "C"` (`gpu_search_init`/`run`/`free`/`lane_multiple`) **inalterada** — `gpu.go` e `search.go` não mudam.

- [ ] **Step 1: Adicionar `AffinePoint` e o helper `to_affine`**

Em `gpu/secp256k1_gpu.cu`, logo após `affine_from_jacobian` (linha 511), adicionar:

```c
// Affine point (x, y). Lanes are stored in this form during the search.
struct AffinePoint {
    fe x, y;
};

// Full Jacobian -> affine (x, y) conversion. One inversion; used only at seed time.
__device__ void to_affine(const ECPoint *p, fe *ax, fe *ay) {
    fe zinv, zinv2, zinv3;
    fe_inv(&p->Z, &zinv);
    fe_sqr(&zinv, &zinv2);
    fe_mul(&p->X, &zinv2, ax);
    fe_mul(&zinv2, &zinv, &zinv3);
    fe_mul(&p->Y, &zinv3, ay);
}
```

- [ ] **Step 2: Reescrever `k_seed` para armazenar afim**

Substituir `k_seed` (linhas 540-544) por:

```c
// Seeds one affine point per lane from its starting scalar.
__global__ void k_seed(const uint64_t *seeds, AffinePoint *pts, int n_lanes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lanes) return;
    ECPoint p;
    scalar_mul_base(seeds + idx * 4, &p);
    to_affine(&p, &pts[idx].x, &pts[idx].y);
}
```

- [ ] **Step 3: Reescrever `k_step` para o loop afim**

Substituir `k_step` inteiro (linhas 554-629) por:

```c
// Each thread walks LANES_PER_THREAD affine lanes forward for `steps` keys.
// Per step: hash + compare every lane, then advance all by +G using ONE batched
// inversion of (x_j - gx) (Montgomery), which both adds G and yields the new
// affine coordinates.
__global__ void k_step(AffinePoint *pts, const uint64_t *seeds, int n_lanes,
                       unsigned long long steps, unsigned long long step_base,
                       uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int base = tid * LANES_PER_THREAD;
    if (base >= n_lanes) return;

    fe gx, gy;
#pragma unroll
    for (int i = 0; i < 4; i++) { gx.v[i] = GX[i]; gy.v[i] = GY[i]; }

    for (unsigned long long s = 0; s < steps; s++) {
        if (d_found_flag) return;

        // 1) Hash each lane's current point and compare to the target.
        for (int j = 0; j < LANES_PER_THREAD; j++) {
            const fe *x = &pts[base + j].x;
            bool oddY = (pts[base + j].y.v[0] & 1ULL) != 0;
            uint8_t h[20];
            hash160_from_affine(x, oddY, h);
            uint32_t w0 = (uint32_t)h[0] | ((uint32_t)h[1] << 8) | ((uint32_t)h[2] << 16) | ((uint32_t)h[3] << 24);
            uint32_t w1 = (uint32_t)h[4] | ((uint32_t)h[5] << 8) | ((uint32_t)h[6] << 16) | ((uint32_t)h[7] << 24);
            uint32_t w2 = (uint32_t)h[8] | ((uint32_t)h[9] << 8) | ((uint32_t)h[10] << 16) | ((uint32_t)h[11] << 24);
            uint32_t w3 = (uint32_t)h[12] | ((uint32_t)h[13] << 8) | ((uint32_t)h[14] << 16) | ((uint32_t)h[15] << 24);
            uint32_t w4 = (uint32_t)h[16] | ((uint32_t)h[17] << 8) | ((uint32_t)h[18] << 16) | ((uint32_t)h[19] << 24);
            if (w0 == t0 && w1 == t1 && w2 == t2 && w3 == t3 && w4 == t4) {
                if (atomicCAS(&d_found_flag, 0u, 1u) == 0u) {
                    const uint64_t *sd = seeds + (base + j) * 4;
                    unsigned long long add = step_base + s;
                    u128 c = (u128)sd[0] + add;
                    d_found_key[0] = (uint64_t)c; c >>= 64;
                    c += sd[1]; d_found_key[1] = (uint64_t)c; c >>= 64;
                    c += sd[2]; d_found_key[2] = (uint64_t)c; c >>= 64;
                    c += sd[3]; d_found_key[3] = (uint64_t)c;
                }
                return;
            }
        }

        // 2) Advance every lane by +G via batched inversion of (x_j - gx).
        fe denom[LANES_PER_THREAD];
        fe prefix[LANES_PER_THREAD];
        fe acc;
        fe_set_u64(&acc, 1);
        for (int j = 0; j < LANES_PER_THREAD; j++) {
            fe_sub(&pts[base + j].x, &gx, &denom[j]);  // x_j - gx
            fe_copy(&prefix[j], &acc);
            if (!fe_is_zero(&denom[j])) {
                fe t; fe_mul(&acc, &denom[j], &t); fe_copy(&acc, &t);
            }
        }
        fe accinv;
        fe_inv(&acc, &accinv);

        for (int j = LANES_PER_THREAD - 1; j >= 0; j--) {
            if (fe_is_zero(&denom[j])) continue;  // x_j == gx: unreachable in range
            fe inv, t;
            fe_mul(&accinv, &prefix[j], &inv);     // inv = 1/(x_j - gx)
            fe_mul(&accinv, &denom[j], &t); fe_copy(&accinv, &t);

            // lambda = (y_j - gy) * inv
            fe num, lam, lam2, x3, y3;
            fe_sub(&pts[base + j].y, &gy, &num);
            fe_mul(&num, &inv, &lam);
            fe_sqr(&lam, &lam2);
            fe_sub(&lam2, &gx, &t);                 // lam^2 - gx
            fe_sub(&t, &pts[base + j].x, &x3);       // x3 = lam^2 - gx - x_j
            fe_sub(&pts[base + j].x, &x3, &t);       // x_j - x3
            fe_mul(&lam, &t, &t);                    // lam*(x_j - x3)
            fe_sub(&t, &pts[base + j].y, &y3);       // y3 = lam*(x_j - x3) - y_j
            fe_copy(&pts[base + j].x, &x3);
            fe_copy(&pts[base + j].y, &y3);
        }
    }
}
```

- [ ] **Step 4: Trocar o tipo de `d_pts` e os usos no host**

Em `gpu/secp256k1_gpu.cu`, na struct `GpuSearchCtx` (linha 638), trocar:
```c
    ECPoint *d_pts;
```
por:
```c
    AffinePoint *d_pts;
```

Em `gpu_search_init` (linha 708), trocar a alocação:
```c
    if (cudaMalloc(&ctx->d_pts, (size_t)n_lanes * sizeof(ECPoint)) != cudaSuccess) {
```
por:
```c
    if (cudaMalloc(&ctx->d_pts, (size_t)n_lanes * sizeof(AffinePoint)) != cudaSuccess) {
```

(`k_seed<<<...>>>(ctx->d_seeds, ctx->d_pts, n_lanes)` na linha 721 e `k_step<<<...>>>(ctx->d_pts, ...)` na linha 733 agora casam com `AffinePoint*` automaticamente. `gpu_search_run` e `gpu_search_free` não precisam de outras mudanças.)

- [ ] **Step 5: Rebuildar e rodar a suíte completa**

Run:
```bash
make clean && make
CGO_ENABLED=1 go test -count=1 .
```
Expected: PASS em todos. Em especial `TestGPUSearchFindsKey` (exercita `k_seed` + `k_step` afins ponta-a-ponta, recuperando a chave `0x1234ABCD`) e `TestGPUFieldInverseMatchesReference`/`TestGPUHash160MatchesReference` (inalterados). Se `TestGPUSearchFindsKey` falhar com "wrong key" ou "no match", a álgebra afim (ordem hash-antes-de-avançar ou a fórmula de `x3`/`y3`) está incorreta — revisar antes de prosseguir.

- [ ] **Step 6: Medir o ganho de throughput (A+B combinados)**

Run:
```bash
CGO_ENABLED=1 go test -count=1 -run '^$' -bench BenchmarkGPUSearchThroughput -benchtime=5s .
```
Expected: `Mkeys/s` maior que o baseline da Task 1 (esperado ~1.5–2x). Anotar o número.

- [ ] **Step 7: Commit**

```bash
git add gpu/secp256k1_gpu.cu
git commit -m "perf: rewrite search step in affine coordinates (one batched inverse per step)"
```

---

### Task 4: Tuning empírico de lanes/ocupação

Com a estrutura afim (menos memória/lane), varrer `LANES_PER_THREAD` e `THREADS_PER_BLOCK` medindo Mkeys/s, e fixar a melhor combinação. Puramente performance; correção é mantida pela suíte.

**Files:**
- Modify: `gpu/secp256k1_gpu.cu` — `#define LANES_PER_THREAD` (linha 546) e `#define THREADS_PER_BLOCK` (linha 635).

**Interfaces:**
- Consumes: `BenchmarkGPUSearchThroughput` (Task 1), suíte de testes.
- Produces: valores finais ajustados de `LANES_PER_THREAD`/`THREADS_PER_BLOCK`.

- [ ] **Step 1: Varrer as combinações**

Para cada `(LANES_PER_THREAD, THREADS_PER_BLOCK)` em
`{16, 24, 32, 48} × {64, 128, 256}`, editar os dois `#define` em
`gpu/secp256k1_gpu.cu`, e rodar:

```bash
make clean && make
CGO_ENABLED=1 go test -count=1 -run TestGPUSearchFindsKey .   # ainda correto?
CGO_ENABLED=1 go test -count=1 -run '^$' -bench BenchmarkGPUSearchThroughput -benchtime=5s .
```
Anotar `Mkeys/s` de cada combinação numa tabela. `LANES_PER_THREAD` alto pode causar spill de local memory e *cair* o throughput — por isso é empírico. (Nota: `gpuSearchLaneMultiple = THREADS_PER_BLOCK * LANES_PER_THREAD`; `targetLanes = 1<<20` em `search.go` é arredondado para baixo a esse múltiplo, então qualquer combinação testada permanece válida.)

- [ ] **Step 2: Fixar a melhor combinação**

Editar os dois `#define` para os valores de maior `Mkeys/s` da varredura.

- [ ] **Step 3: Verificação final**

Run:
```bash
make clean && make
CGO_ENABLED=1 go test -count=1 .
CGO_ENABLED=1 go test -count=1 -run '^$' -bench BenchmarkGPUSearchThroughput -benchtime=5s .
```
Expected: todos os testes PASS; `Mkeys/s` na melhor configuração (≥ o número da Task 3 Step 6).

- [ ] **Step 4: Commit**

```bash
git add gpu/secp256k1_gpu.cu
git commit -m "perf: tune LANES_PER_THREAD/THREADS_PER_BLOCK for affine kernel"
```

---

## Self-Review

**Spec coverage:**
- Spec "Mudança 1 A — inversão addition-chain" → Task 2. ✓
- Spec "Mudança 1 B — redesign afim" → Task 3. ✓
- Spec "Caso de borda denom 0" → Task 3 Step 3 (`if (fe_is_zero(&denom[j])) continue;`). ✓
- Spec "Seeding em afim" → Task 3 Step 2 (`k_seed` + `to_affine`). ✓
- Spec "Verificação Mudança 1 (make test -count=1, hash160 + search test, medir Mkeys/s)" → Task 2 Steps 7-8, Task 3 Steps 5-6; instrumento de medição em Task 1. ✓
- Spec "Mudança 2 C — tuning LANES_PER_THREAD/THREADS_PER_BLOCK, empírico, depois da Mudança 1" → Task 4. ✓
- Spec "Interface extern C inalterada / search.go e gpu.go inalterados" → Task 3 Step 4 (só troca o tipo interno de `d_pts`). ✓ (gpu.go é modificado na Task 2 apenas para adicionar o hook de teste `gpuFeInvBatch`, não para a busca.)

**Placeholder scan:** Sem TBD/TODO; todo passo de código tem o código completo. ✓

**Type consistency:** `AffinePoint{fe x, y}` definido na Task 3 Step 1, usado consistentemente em `k_seed` (Step 2), `k_step` (Step 3) e `GpuSearchCtx::d_pts` (Step 4). `gpu_fe_inv_batch`/`gpuFeInvBatch` com assinatura `n*32` bytes consistente entre .cu/.h/.go/test (Task 2). `to_affine(const ECPoint*, fe*, fe*)` definido e usado só em `k_seed`. ✓
