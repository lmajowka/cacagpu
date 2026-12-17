package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"math/big"
	"os"
	"time"
)

// targetWalks is the number of independent walks searched in parallel on the
// GPU — one per kernel thread. Each walk gets its own uniformly-random start in
// [minKey, maxKey] and sweeps outward a block of keys at a time. It is rounded
// down to a multiple of the kernel's walk granularity. 64K walks is several
// times the card's resident-thread count, which is enough to hide launch tails
// without inflating seeding cost or the per-thread scratch footprint.
const targetWalks = 1 << 16

// roundsPerLaunch is how many rounds each walk advances per kernel launch. The
// launch is synchronous, so this bounds how often we can print progress and
// re-check for a match; it trades scheduling overhead against responsiveness.
// One round is already ~17M keys across all walks, so a couple is plenty.
const roundsPerLaunch = 2

// searchForPrivateKey searches for a private key whose compressed public key
// hashes to targetHash160, within [minKey, maxKey], on the NVIDIA GPU. Walks
// sweep outward from random starts and may pass maxKey on huge puzzle ranges
// (harmless: only the in-range key produces the target hash160).
func searchForPrivateKey(minKey, maxKey *big.Int, targetHash160 []byte) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		fmt.Printf("%sNo CUDA-capable GPU found: %v%s\n", ColorRed, err, ColorReset)
		return
	}
	if name, err := gpuDeviceName(); err == nil {
		fmt.Printf("%sUsing GPU: %s%s%s\n", ColorBlue, ColorBoldCyan, name, ColorReset)
	}

	// Inclusive count of keys in the range.
	rangeLen := new(big.Int).Sub(maxKey, minKey)
	rangeLen.Add(rangeLen, big.NewInt(1))

	// Choose a walk count that is a multiple of the kernel granularity and no
	// larger than the range itself (only relevant for tiny ranges).
	mult := gpuSearchWalkMultiple()
	keysPerRound := gpuSearchKeysPerRound()
	nWalks := targetWalks
	if big.NewInt(int64(nWalks)).Cmp(rangeLen) > 0 && rangeLen.IsInt64() {
		nWalks = int(rangeLen.Int64())
	}
	nWalks = (nWalks / mult) * mult
	if nWalks < mult {
		nWalks = mult
	}

	// Give every walk its own uniformly-random starting key in [minKey, maxKey],
	// laid out as nWalks consecutive big-endian 32-byte scalars. A walk covers
	// keys on both sides of its seed, so keep every seed above that half-width;
	// only reachable for the tiny low-numbered puzzles.
	minSeed := big.NewInt(int64(keysPerRound / 2))
	seeds := make([]byte, nWalks*32)
	var firstSeed *big.Int
	for i := 0; i < nWalks; i++ {
		off, err := rand.Int(rand.Reader, rangeLen)
		if err != nil {
			off = big.NewInt(0)
		}
		key := off.Add(off, minKey)
		if key.Cmp(minSeed) < 0 {
			key.Set(minSeed)
		}
		if i == 0 {
			firstSeed = new(big.Int).Set(key)
		}
		kb := key.Bytes()
		copy(seeds[i*32+32-len(kb):(i+1)*32], kb)
	}

	fmt.Printf("%sStarting GPU key search with %d walks x %d keys/round...%s\n",
		ColorBlue, nWalks, keysPerRound, ColorReset)
	fmt.Printf("%sRandom start point (walk 0): %s%s%s\n",
		ColorCyan, ColorBoldCyan, hex.EncodeToString(firstSeed.Bytes()), ColorReset)

	s, err := gpuSearchInit(targetHash160, seeds, nWalks)
	if err != nil {
		fmt.Printf("%sGPU init failed: %v%s\n", ColorRed, err, ColorReset)
		return
	}
	defer s.free()

	startTime := time.Now()
	lastReport := startTime
	var totalKeys, lastKeys uint64

	for {
		found, key, err := s.run(roundsPerLaunch)
		if err != nil {
			fmt.Printf("%sGPU search error: %v%s\n", ColorRed, err, ColorReset)
			return
		}
		totalKeys += uint64(nWalks) * roundsPerLaunch * uint64(keysPerRound)

		if found {
			reportMatch(key, targetHash160)
			return
		}

		// Report both the cumulative average and the rate over just the last
		// interval. The card boosts above its sustained clock when cold, so the
		// cumulative figure stays optimistic for minutes; the interval rate is
		// what to compare when benchmarking.
		if now := time.Now(); now.Sub(lastReport) >= 10*time.Second {
			avg := float64(totalKeys) / now.Sub(startTime).Seconds()
			cur := float64(totalKeys-lastKeys) / now.Sub(lastReport).Seconds()
			lastReport, lastKeys = now, totalKeys
			fmt.Printf("%sChecked %d keys (%.2f Mkeys/sec now, %.2f avg)%s\n",
				ColorCyan, totalKeys, cur/1e6, avg/1e6, ColorReset)
		}
	}
}

// reportMatch verifies the target hash160 before printing or saving the key.
func reportMatch(foundKey, targetHash160 []byte) {
	h160, err := privateKeyToHash160(foundKey)
	if err != nil {
		fmt.Printf("%sFound a key but failed to verify it: %v%s\n", ColorRed, err, ColorReset)
		return
	}
	if !bytes.Equal(h160, targetHash160) {
		fmt.Printf("%sVerification failed: hash160 does not match the target.%s\n", ColorRed, ColorReset)
		return
	}
	privateKeyHex := hex.EncodeToString(foundKey)
	hash160Hex := hex.EncodeToString(h160)

	fmt.Printf("\n%sMATCH FOUND!%s\n", ColorBoldGreen, ColorReset)
	fmt.Printf("%sPrivate Key: %s%s%s\n", ColorGreen, ColorBoldGreen, privateKeyHex, ColorReset)
	fmt.Printf("%sHash160: %s%s%s\n", ColorGreen, ColorBoldGreen, hash160Hex, ColorReset)

	filename := "found_key_" + hash160Hex[:8] + ".txt"
	content := fmt.Sprintf("Private Key: %s\nHash160: %s\nFound at: %s",
		privateKeyHex, hash160Hex, time.Now().Format(time.RFC3339))
	if err := os.WriteFile(filename, []byte(content), 0600); err != nil {
		fmt.Printf("%sError writing key to file: %s%s\n", ColorRed, err, ColorReset)
	} else {
		fmt.Printf("%sPrivate key saved to file: %s%s%s\n", ColorGreen, ColorBoldGreen, filename, ColorReset)
	}
}
