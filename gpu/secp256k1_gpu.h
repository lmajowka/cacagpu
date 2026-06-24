#ifndef SECP256K1_GPU_H
#define SECP256K1_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

/* Number of CUDA-capable devices, or a negative CUDA error code. */
int gpu_device_count(void);

/* Writes the name of device 0 into buf (NUL-terminated). Returns 0 on success. */
int gpu_device_name(char *buf, int buflen);

/*
 * Computes hash160(compressed_pubkey(priv)) for n private keys on the GPU.
 * keys:   n * 32 bytes, each a big-endian private key scalar.
 * out20:  n * 20 bytes, filled with the resulting hash160 values.
 * Returns 0 on success, negative CUDA error code on failure.
 * Intended for correctness testing against the CPU reference.
 */
int gpu_hash160_batch(const unsigned char *keys, int n, unsigned char *out20);

/*
 * Computes a^(-1) mod p for n field elements on the GPU (addition-chain inverse).
 * in/out: n * 32 bytes each, big-endian. Inverse of 0 is defined as 0.
 * Returns 0 on success, negative CUDA error code on failure. For testing.
 */
int gpu_fe_inv_batch(const unsigned char *in, int n, unsigned char *out);

/* Opaque search context holding persistent device state across run calls. */
typedef struct GpuSearchCtx GpuSearchCtx;

/*
 * Initializes a search:
 *   target20:  the 20-byte hash160 to find.
 *   seeds_be:  n_lanes * 32 bytes, each a big-endian starting private key.
 * Each lane walks forward (key += 1 per step) from its seed. Returns NULL on
 * failure. n_lanes must be a multiple of gpu_search_lane_multiple().
 */
GpuSearchCtx *gpu_search_init(const unsigned char *target20,
                              const unsigned char *seeds_be, int n_lanes);

/* Lanes must be a multiple of this (threads-per-block * lanes-per-thread). */
int gpu_search_lane_multiple(void);

/*
 * Advances every lane by `steps` keys, checking each against the target.
 * On match, writes the 32-byte big-endian private key into found_key_be and
 * returns 1. Returns 0 if no match in this batch, negative on CUDA error.
 */
int gpu_search_run(GpuSearchCtx *ctx, unsigned long long steps,
                   unsigned char found_key_be[32]);

void gpu_search_free(GpuSearchCtx *ctx);

#ifdef __cplusplus
}
#endif

#endif /* SECP256K1_GPU_H */
