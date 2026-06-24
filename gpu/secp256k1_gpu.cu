// secp256k1 + hash160 on the GPU.
//
// Field elements are 256-bit values held as four little-endian 64-bit limbs
// (v[0] is least significant), kept fully reduced in [0, p) after every op.
// EC points are Jacobian (X, Y, Z); Z == 0 denotes the point at infinity.
//
// Correctness is validated against the btcec CPU reference in Go (gpu_test.go);
// any silent arithmetic bug shows up there, not as a crash.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "secp256k1_gpu.h"

typedef unsigned __int128 u128;

// ---------------------------------------------------------------------------
// Field arithmetic mod p = 2^256 - 2^32 - 977
// ---------------------------------------------------------------------------

struct fe {
    uint64_t v[4];
};

// p and the reduction constant c, where 2^256 ≡ c (mod p), c = 2^32 + 977.
__device__ __constant__ uint64_t P[4] = {
    0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
__device__ __constant__ uint64_t C_RED = 0x1000003D1ULL;

__device__ __forceinline__ void fe_set_zero(fe *r) {
    r->v[0] = r->v[1] = r->v[2] = r->v[3] = 0;
}
__device__ __forceinline__ void fe_set_u64(fe *r, uint64_t x) {
    r->v[0] = x; r->v[1] = r->v[2] = r->v[3] = 0;
}
__device__ __forceinline__ void fe_copy(fe *r, const fe *a) {
    r->v[0] = a->v[0]; r->v[1] = a->v[1]; r->v[2] = a->v[2]; r->v[3] = a->v[3];
}
__device__ __forceinline__ bool fe_is_zero(const fe *a) {
    return (a->v[0] | a->v[1] | a->v[2] | a->v[3]) == 0;
}
__device__ __forceinline__ bool fe_eq(const fe *a, const fe *b) {
    return a->v[0] == b->v[0] && a->v[1] == b->v[1] &&
           a->v[2] == b->v[2] && a->v[3] == b->v[3];
}

// Returns true if a >= p.
__device__ __forceinline__ bool fe_ge_p(const fe *a) {
    if (a->v[3] != P[3]) return a->v[3] > P[3];
    if (a->v[2] != P[2]) return a->v[2] > P[2];
    if (a->v[1] != P[1]) return a->v[1] > P[1];
    return a->v[0] >= P[0];
}

// r -= p (caller guarantees r >= p).
__device__ __forceinline__ void fe_sub_p(fe *r) {
    u128 t;
    uint64_t borrow = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        t = (u128)r->v[i] - P[i] - borrow;
        r->v[i] = (uint64_t)t;
        borrow = (uint64_t)(t >> 64) & 1;
    }
}

__device__ void fe_add(const fe *a, const fe *b, fe *r) {
    u128 t = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        t += (u128)a->v[i] + b->v[i];
        r->v[i] = (uint64_t)t;
        t >>= 64;
    }
    // a,b < p so a+b < 2p < 2^257: at most one extra subtraction needed.
    if ((uint64_t)t) fe_sub_p(r);
    else if (fe_ge_p(r)) fe_sub_p(r);
}

__device__ void fe_sub(const fe *a, const fe *b, fe *r) {
    u128 t;
    uint64_t borrow = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        t = (u128)a->v[i] - b->v[i] - borrow;
        r->v[i] = (uint64_t)t;
        borrow = (uint64_t)(t >> 64) & 1;
    }
    if (borrow) {  // result was negative: add p back.
        u128 c = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            c += (u128)r->v[i] + P[i];
            r->v[i] = (uint64_t)c;
            c >>= 64;
        }
    }
}

// 256x256 -> 512-bit schoolbook product (t little-endian, 8 limbs).
__device__ void mul_wide(const uint64_t a[4], const uint64_t b[4], uint64_t t[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) t[i] = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t carry = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            u128 cur = (u128)a[i] * b[j] + t[i + j] + carry;
            t[i + j] = (uint64_t)cur;
            carry = (uint64_t)(cur >> 64);
        }
        t[i + 4] = carry;
    }
}

// Reduces a 512-bit value (8 limbs) mod p into r.
__device__ void fe_reduce_wide(const uint64_t t[8], fe *r) {
    // value = lo + hi * 2^256 ≡ lo + hi * c (mod p), with c < 2^33.
    const uint64_t c = C_RED;

    // m = hi * c  (4 limbs + a small carry m4).
    uint64_t m[4];
    uint64_t carry = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        u128 cur = (u128)t[i + 4] * c + carry;
        m[i] = (uint64_t)cur;
        carry = (uint64_t)(cur >> 64);
    }
    uint64_t m4 = carry;  // < 2^33

    // r = lo + m
    u128 acc = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        acc += (u128)t[i] + m[i];
        r->v[i] = (uint64_t)acc;
        acc >>= 64;
    }
    uint64_t of = m4 + (uint64_t)acc;  // overflow beyond 2^256, < 2^34

    // Fold the overflow back in: each iteration adds of*c (< 2^67); converges.
    while (of) {
        u128 prod = (u128)of * c;
        uint64_t add0 = (uint64_t)prod;
        uint64_t add1 = (uint64_t)(prod >> 64);
        u128 a0 = (u128)r->v[0] + add0;
        r->v[0] = (uint64_t)a0;
        uint64_t cr = (uint64_t)(a0 >> 64);
        u128 a1 = (u128)r->v[1] + add1 + cr;
        r->v[1] = (uint64_t)a1;
        cr = (uint64_t)(a1 >> 64);
        u128 a2 = (u128)r->v[2] + cr;
        r->v[2] = (uint64_t)a2;
        cr = (uint64_t)(a2 >> 64);
        u128 a3 = (u128)r->v[3] + cr;
        r->v[3] = (uint64_t)a3;
        of = (uint64_t)(a3 >> 64);
    }
    if (fe_ge_p(r)) fe_sub_p(r);
}

__device__ void fe_mul(const fe *a, const fe *b, fe *r) {
    uint64_t t[8];
    mul_wide(a->v, b->v, t);
    fe_reduce_wide(t, r);
}

__device__ __forceinline__ void fe_sqr(const fe *a, fe *r) { fe_mul(a, a, r); }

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

// Big-endian 32-byte serialization (most significant byte first).
__device__ void fe_to_bytes_be(const fe *a, uint8_t out[32]) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t limb = a->v[3 - i];
#pragma unroll
        for (int b = 0; b < 8; b++) {
            out[i * 8 + b] = (uint8_t)(limb >> (56 - 8 * b));
        }
    }
}

// ---------------------------------------------------------------------------
// EC arithmetic (Jacobian coordinates, curve a = 0)
// ---------------------------------------------------------------------------

struct ECPoint {
    fe X, Y, Z;
};

// Generator G (affine).
__device__ __constant__ uint64_t GX[4] = {
    0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL,
    0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL};
__device__ __constant__ uint64_t GY[4] = {
    0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL,
    0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL};

__device__ __forceinline__ void fe_mul2(const fe *a, fe *r) { fe_add(a, a, r); }
__device__ __forceinline__ void fe_mul3(const fe *a, fe *r) {
    fe t; fe_add(a, a, &t); fe_add(&t, a, r);
}

// Point doubling (dbl-2009-l).
__device__ void point_double(const ECPoint *p, ECPoint *r) {
    if (fe_is_zero(&p->Z) || fe_is_zero(&p->Y)) {
        fe_set_zero(&r->X); fe_set_u64(&r->Y, 1); fe_set_zero(&r->Z);
        return;
    }
    fe A, B, Cc, D, E, F, t, t2;
    fe_sqr(&p->X, &A);          // A = X^2
    fe_sqr(&p->Y, &B);          // B = Y^2
    fe_sqr(&B, &Cc);            // C = B^2
    fe_add(&p->X, &B, &t);      // X+B
    fe_sqr(&t, &t);             // (X+B)^2
    fe_sub(&t, &A, &t);         // - A
    fe_sub(&t, &Cc, &t);        // - C
    fe_mul2(&t, &D);            // D = 2*((X+B)^2 - A - C)
    fe_mul3(&A, &E);            // E = 3*A
    fe_sqr(&E, &F);             // F = E^2
    fe_mul2(&D, &t);            // 2D
    fe_sub(&F, &t, &r->X);      // X3 = F - 2D
    fe_sub(&D, &r->X, &t);      // D - X3
    fe_mul(&E, &t, &t);         // E*(D - X3)
    fe_mul2(&Cc, &t2); fe_mul2(&t2, &t2); fe_mul2(&t2, &t2);  // 8C
    fe_sub(&t, &t2, &r->Y);     // Y3 = E*(D-X3) - 8C
    fe_mul(&p->Y, &p->Z, &t);   // Y*Z
    fe_mul2(&t, &r->Z);         // Z3 = 2*Y*Z
}

// Mixed addition: Jacobian p + affine (qx, qy)  (madd-2007-bl).
__device__ void point_add_affine(const ECPoint *p, const fe *qx, const fe *qy,
                                 ECPoint *r) {
    if (fe_is_zero(&p->Z)) {  // p is infinity -> result = Q.
        fe_copy(&r->X, qx);
        fe_copy(&r->Y, qy);
        fe_set_u64(&r->Z, 1);
        return;
    }
    fe Z1Z1, U2, S2, H, HH, I, J, rr, V, t, t2;
    fe_sqr(&p->Z, &Z1Z1);       // Z1Z1 = Z1^2
    fe_mul(qx, &Z1Z1, &U2);     // U2 = X2*Z1Z1
    fe_mul(&p->Z, &Z1Z1, &t);   // Z1*Z1Z1
    fe_mul(qy, &t, &S2);        // S2 = Y2*Z1^3
    fe_sub(&U2, &p->X, &H);     // H = U2 - X1
    if (fe_is_zero(&H)) {
        fe_sub(&S2, &p->Y, &t);
        if (fe_is_zero(&t)) {   // P == Q -> double.
            point_double(p, r);
            return;
        }
        // P == -Q -> infinity.
        fe_set_zero(&r->X); fe_set_u64(&r->Y, 1); fe_set_zero(&r->Z);
        return;
    }
    fe_sqr(&H, &HH);            // HH = H^2
    fe_mul2(&HH, &I); fe_mul2(&I, &I);  // I = 4*HH
    fe_mul(&H, &I, &J);        // J = H*I
    fe_sub(&S2, &p->Y, &t);    // S2 - Y1
    fe_mul2(&t, &rr);          // r = 2*(S2 - Y1)
    fe_mul(&p->X, &I, &V);     // V = X1*I
    fe_sqr(&rr, &t);           // r^2
    fe_sub(&t, &J, &t);        // - J
    fe_mul2(&V, &t2);          // 2V
    fe_sub(&t, &t2, &r->X);    // X3 = r^2 - J - 2V
    fe_sub(&V, &r->X, &t);     // V - X3
    fe_mul(&rr, &t, &t);       // r*(V - X3)
    fe_mul(&p->Y, &J, &t2);    // Y1*J
    fe_mul2(&t2, &t2);         // 2*Y1*J
    fe_sub(&t, &t2, &r->Y);    // Y3
    fe_add(&p->Z, &H, &t);     // Z1 + H
    fe_sqr(&t, &t);            // (Z1+H)^2
    fe_sub(&t, &Z1Z1, &t);     // - Z1Z1
    fe_sub(&t, &HH, &r->Z);    // Z3 = (Z1+H)^2 - Z1Z1 - HH
}

// R = k * G via double-and-add (k little-endian limbs). Used only for seeding.
__device__ void scalar_mul_base(const uint64_t k[4], ECPoint *r) {
    fe gx, gy;
#pragma unroll
    for (int i = 0; i < 4; i++) { gx.v[i] = GX[i]; gy.v[i] = GY[i]; }
    fe_set_zero(&r->X); fe_set_u64(&r->Y, 1); fe_set_zero(&r->Z);  // infinity
    for (int limb = 3; limb >= 0; limb--) {
        uint64_t e = k[limb];
        for (int bit = 63; bit >= 0; bit--) {
            ECPoint t;
            point_double(r, &t);
            *r = t;
            if ((e >> bit) & 1ULL) {
                ECPoint t2;
                point_add_affine(r, &gx, &gy, &t2);
                *r = t2;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SHA-256 (single 512-bit block)
// ---------------------------------------------------------------------------

__device__ __constant__ uint32_t SHA_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROTR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

// Hashes a 64-byte block (big-endian words) producing 8 state words.
__device__ void sha256_block(const uint8_t block[64], uint32_t h[8]) {
    h[0] = 0x6a09e667; h[1] = 0xbb67ae85; h[2] = 0x3c6ef372; h[3] = 0xa54ff53a;
    h[4] = 0x510e527f; h[5] = 0x9b05688c; h[6] = 0x1f83d9ab; h[7] = 0x5be0cd19;

    uint32_t w[64];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
#pragma unroll
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROTR32(w[i - 15], 7) ^ ROTR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROTR32(w[i - 2], 17) ^ ROTR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
#pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROTR32(e, 6) ^ ROTR32(e, 11) ^ ROTR32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = ROTR32(a, 2) ^ ROTR32(a, 13) ^ ROTR32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

// ---------------------------------------------------------------------------
// RIPEMD-160 (single 512-bit block)
// ---------------------------------------------------------------------------

#define ROL32(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

__device__ __constant__ int RL[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
    1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13};
__device__ __constant__ int RR[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
    6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
    8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11};
__device__ __constant__ int SL[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
    7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
    11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6};
__device__ __constant__ int SR[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
    9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
    15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11};

__device__ __forceinline__ uint32_t rmd_f(int round, uint32_t x, uint32_t y, uint32_t z) {
    switch (round) {
        case 0: return x ^ y ^ z;
        case 1: return (x & y) | (~x & z);
        case 2: return (x | ~y) ^ z;
        case 3: return (x & z) | (y & ~z);
        default: return x ^ (y | ~z);
    }
}

// Hashes a 64-byte block (little-endian words) -> 20-byte digest (LE words).
__device__ void ripemd160_block(const uint8_t block[64], uint8_t out[20]) {
    uint32_t X[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
        X[i] = ((uint32_t)block[i * 4]) |
               ((uint32_t)block[i * 4 + 1] << 8) |
               ((uint32_t)block[i * 4 + 2] << 16) |
               ((uint32_t)block[i * 4 + 3] << 24);
    }
    const uint32_t KL[5] = {0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E};
    const uint32_t KR[5] = {0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000};

    uint32_t h0 = 0x67452301, h1 = 0xEFCDAB89, h2 = 0x98BADCFE,
             h3 = 0x10325476, h4 = 0xC3D2E1F0;

    uint32_t al = h0, bl = h1, cl = h2, dl = h3, el = h4;
    uint32_t ar = h0, br = h1, cr = h2, dr = h3, er = h4;

    for (int j = 0; j < 80; j++) {
        int round = j / 16;
        uint32_t t = ROL32(al + rmd_f(round, bl, cl, dl) + X[RL[j]] + KL[round], SL[j]) + el;
        al = el; el = dl; dl = ROL32(cl, 10); cl = bl; bl = t;

        int rround = 4 - round;
        t = ROL32(ar + rmd_f(rround, br, cr, dr) + X[RR[j]] + KR[round], SR[j]) + er;
        ar = er; er = dr; dr = ROL32(cr, 10); cr = br; br = t;
    }

    uint32_t t = h1 + cl + dr;
    h1 = h2 + dl + er;
    h2 = h3 + el + ar;
    h3 = h4 + al + br;
    h4 = h0 + bl + cr;
    h0 = t;

    uint32_t hs[5] = {h0, h1, h2, h3, h4};
#pragma unroll
    for (int i = 0; i < 5; i++) {
        out[i * 4]     = (uint8_t)(hs[i]);
        out[i * 4 + 1] = (uint8_t)(hs[i] >> 8);
        out[i * 4 + 2] = (uint8_t)(hs[i] >> 16);
        out[i * 4 + 3] = (uint8_t)(hs[i] >> 24);
    }
}

// hash160 = RIPEMD160(SHA256(0x02|0x03 || x)) for affine x and y-parity.
__device__ void hash160_from_affine(const fe *x, bool oddY, uint8_t out[20]) {
    uint8_t block[64];
#pragma unroll
    for (int i = 0; i < 64; i++) block[i] = 0;
    block[0] = oddY ? 0x03 : 0x02;
    fe_to_bytes_be(x, block + 1);   // 32 big-endian bytes
    block[33] = 0x80;               // padding
    block[62] = 0x01;               // length 264 bits = 0x108
    block[63] = 0x08;

    uint32_t h[8];
    sha256_block(block, h);

    uint8_t rmd_in[64];
#pragma unroll
    for (int i = 0; i < 64; i++) rmd_in[i] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {   // sha digest, big-endian words
        rmd_in[i * 4]     = (uint8_t)(h[i] >> 24);
        rmd_in[i * 4 + 1] = (uint8_t)(h[i] >> 16);
        rmd_in[i * 4 + 2] = (uint8_t)(h[i] >> 8);
        rmd_in[i * 4 + 3] = (uint8_t)(h[i]);
    }
    rmd_in[32] = 0x80;              // padding
    rmd_in[56] = 0x00;             // length 256 bits = 0x100, little-endian
    rmd_in[57] = 0x01;

    ripemd160_block(rmd_in, out);
}

// Converts a Jacobian point with precomputed 1/Z into affine x and y-parity.
__device__ void affine_from_jacobian(const ECPoint *p, const fe *zinv,
                                     fe *x, bool *oddY) {
    fe zinv2, zinv3, y;
    fe_sqr(zinv, &zinv2);
    fe_mul(&p->X, &zinv2, x);
    fe_mul(&zinv2, zinv, &zinv3);
    fe_mul(&p->Y, &zinv3, &y);
    *oddY = (y.v[0] & 1ULL) != 0;
}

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

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// One thread per key: hash160 of n big-endian private keys (test helper).
__global__ void k_hash160_batch(const uint8_t *keys, int n, uint8_t *out20) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t *kb = keys + idx * 32;
    uint64_t k[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {  // big-endian bytes -> little-endian limbs
        uint64_t limb = 0;
#pragma unroll
        for (int b = 0; b < 8; b++) limb = (limb << 8) | kb[(3 - i) * 8 + b];
        k[i] = limb;
    }
    ECPoint p;
    scalar_mul_base(k, &p);
    fe zinv, x;
    bool oddY;
    fe_inv(&p.Z, &zinv);
    affine_from_jacobian(&p, &zinv, &x, &oddY);
    hash160_from_affine(&x, oddY, out20 + idx * 20);
}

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

// Seeds one affine point per lane from its starting scalar.
__global__ void k_seed(const uint64_t *seeds, AffinePoint *pts, int n_lanes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_lanes) return;
    ECPoint p;
    scalar_mul_base(seeds + idx * 4, &p);
    to_affine(&p, &pts[idx].x, &pts[idx].y);
}

// Tuned empirically on a GTX 1660 SUPER (sm_75); not a portable constant.
#define LANES_PER_THREAD 48

// Search state shared with the host via device globals.
__device__ uint32_t d_found_flag;
__device__ uint64_t d_found_key[4];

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
                fe roll; fe_mul(&acc, &denom[j], &roll); fe_copy(&acc, &roll);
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

// ---------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------

#define THREADS_PER_BLOCK 128

struct GpuSearchCtx {
    AffinePoint *d_pts;
    uint64_t *d_seeds;
    int n_lanes;
    unsigned long long step_base;
    uint32_t target[5];
};

static int seeds_be_to_limbs(const uint8_t *seeds_be, int n_lanes, uint64_t *out) {
    for (int i = 0; i < n_lanes; i++) {
        const uint8_t *s = seeds_be + i * 32;
        for (int l = 0; l < 4; l++) {
            uint64_t limb = 0;
            for (int b = 0; b < 8; b++) limb = (limb << 8) | s[(3 - l) * 8 + b];
            out[i * 4 + l] = limb;
        }
    }
    return 0;
}

extern "C" int gpu_device_count(void) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) return -(int)e;
    return n;
}

extern "C" int gpu_device_name(char *buf, int buflen) {
    cudaDeviceProp prop;
    cudaError_t e = cudaGetDeviceProperties(&prop, 0);
    if (e != cudaSuccess) return -(int)e;
    snprintf(buf, buflen, "%s", prop.name);
    return 0;
}

extern "C" int gpu_search_lane_multiple(void) {
    return THREADS_PER_BLOCK * LANES_PER_THREAD;
}

extern "C" int gpu_hash160_batch(const uint8_t *keys, int n, uint8_t *out20) {
    uint8_t *d_keys = nullptr, *d_out = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_keys, (size_t)n * 32)) != cudaSuccess) return -(int)e;
    if ((e = cudaMalloc(&d_out, (size_t)n * 20)) != cudaSuccess) { cudaFree(d_keys); return -(int)e; }
    cudaMemcpy(d_keys, keys, (size_t)n * 32, cudaMemcpyHostToDevice);
    int blocks = (n + 255) / 256;
    k_hash160_batch<<<blocks, 256>>>(d_keys, n, d_out);
    e = cudaDeviceSynchronize();
    if (e == cudaSuccess) cudaMemcpy(out20, d_out, (size_t)n * 20, cudaMemcpyDeviceToHost);
    cudaFree(d_keys);
    cudaFree(d_out);
    return e == cudaSuccess ? 0 : -(int)e;
}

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

extern "C" GpuSearchCtx *gpu_search_init(const uint8_t *target20,
                                         const uint8_t *seeds_be, int n_lanes) {
    if (n_lanes <= 0 || n_lanes % gpu_search_lane_multiple() != 0) return nullptr;

    GpuSearchCtx *ctx = new GpuSearchCtx();
    ctx->n_lanes = n_lanes;
    ctx->step_base = 0;
    for (int i = 0; i < 5; i++) {
        ctx->target[i] = (uint32_t)target20[i * 4] |
                         ((uint32_t)target20[i * 4 + 1] << 8) |
                         ((uint32_t)target20[i * 4 + 2] << 16) |
                         ((uint32_t)target20[i * 4 + 3] << 24);
    }

    uint64_t *h_seeds = (uint64_t *)malloc((size_t)n_lanes * 4 * sizeof(uint64_t));
    seeds_be_to_limbs(seeds_be, n_lanes, h_seeds);

    if (cudaMalloc(&ctx->d_pts, (size_t)n_lanes * sizeof(AffinePoint)) != cudaSuccess) {
        free(h_seeds); delete ctx; return nullptr;
    }
    if (cudaMalloc(&ctx->d_seeds, (size_t)n_lanes * 4 * sizeof(uint64_t)) != cudaSuccess) {
        cudaFree(ctx->d_pts); free(h_seeds); delete ctx; return nullptr;
    }
    cudaMemcpy(ctx->d_seeds, h_seeds, (size_t)n_lanes * 4 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    free(h_seeds);

    uint32_t zero = 0;
    cudaMemcpyToSymbol(d_found_flag, &zero, sizeof(zero));

    int blocks = (n_lanes + 255) / 256;
    k_seed<<<blocks, 256>>>(ctx->d_seeds, ctx->d_pts, n_lanes);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(ctx->d_pts); cudaFree(ctx->d_seeds); delete ctx; return nullptr;
    }
    return ctx;
}

extern "C" int gpu_search_run(GpuSearchCtx *ctx, unsigned long long steps,
                              uint8_t found_key_be[32]) {
    int threads = ctx->n_lanes / LANES_PER_THREAD;
    int blocks = (threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    k_step<<<blocks, THREADS_PER_BLOCK>>>(
        ctx->d_pts, ctx->d_seeds, ctx->n_lanes, steps, ctx->step_base,
        ctx->target[0], ctx->target[1], ctx->target[2], ctx->target[3], ctx->target[4]);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return -(int)e;
    ctx->step_base += steps;

    uint32_t flag = 0;
    cudaMemcpyFromSymbol(&flag, d_found_flag, sizeof(flag));
    if (!flag) return 0;

    uint64_t key[4];
    cudaMemcpyFromSymbol(key, d_found_key, sizeof(key));
    for (int i = 0; i < 4; i++) {  // little-endian limbs -> big-endian bytes
        uint64_t limb = key[3 - i];
        for (int b = 0; b < 8; b++) found_key_be[i * 8 + b] = (uint8_t)(limb >> (56 - 8 * b));
    }
    return 1;
}

extern "C" void gpu_search_free(GpuSearchCtx *ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_pts);
    cudaFree(ctx->d_seeds);
    delete ctx;
}
