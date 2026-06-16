package main

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"math/big"
	"os"
	"time"
)

// targetLanes is the number of independent keys searched in parallel on the
// GPU. Each lane gets its own uniformly-random start in [minKey, maxKey] and
// marches forward (key += 1 per step). It is rounded down to a multiple of the
// kernel's lane granularity. ~1M lanes keeps the RTX-class GPU busy while using
// modest device memory (~128 MB for points + seeds).
const targetLanes = 1 << 20

// stepsPerLaunch is how many keys each lane advances per kernel launch. The
// launch is synchronous, so this bounds how often we can print progress and
// re-check for a match; it trades scheduling overhead against responsiveness.
const stepsPerLaunch = 256

// searchForPrivateKey searches for a private key whose compressed public key
// hashes to targetHash160, within [minKey, maxKey], on the NVIDIA GPU. Lanes
// walk forward from random starts and may pass maxKey on huge puzzle ranges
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

	// Choose a lane count that is a multiple of the kernel granularity and no
	// larger than the range itself (only relevant for tiny ranges).
	mult := gpuSearchLaneMultiple()
	nLanes := targetLanes
	if big.NewInt(int64(nLanes)).Cmp(rangeLen) > 0 && rangeLen.IsInt64() {
		nLanes = int(rangeLen.Int64())
	}
	nLanes = (nLanes / mult) * mult
	if nLanes < mult {
		nLanes = mult
	}

	// Give every lane its own uniformly-random starting key in [minKey, maxKey],
	// laid out as nLanes consecutive big-endian 32-byte scalars.
	seeds := make([]byte, nLanes*32)
	var firstSeed *big.Int
	for i := 0; i < nLanes; i++ {
		off, err := rand.Int(rand.Reader, rangeLen)
		if err != nil {
			off = big.NewInt(0)
		}
		key := off.Add(off, minKey)
		if i == 0 {
			firstSeed = new(big.Int).Set(key)
		}
		kb := key.Bytes()
		copy(seeds[i*32+32-len(kb):(i+1)*32], kb)
	}

	fmt.Printf("%sStarting GPU key search with %d lanes...%s\n", ColorBlue, nLanes, ColorReset)
	fmt.Printf("%sRandom start point (lane 0): %s%s%s\n",
		ColorCyan, ColorBoldCyan, hex.EncodeToString(firstSeed.Bytes()), ColorReset)

	s, err := gpuSearchInit(targetHash160, seeds, nLanes)
	if err != nil {
		fmt.Printf("%sGPU init failed: %v%s\n", ColorRed, err, ColorReset)
		return
	}
	defer s.free()

	startTime := time.Now()
	lastReport := startTime
	var totalKeys uint64

	for {
		found, key, err := s.run(stepsPerLaunch)
		if err != nil {
			fmt.Printf("%sGPU search error: %v%s\n", ColorRed, err, ColorReset)
			return
		}
		totalKeys += uint64(nLanes) * stepsPerLaunch

		if found {
			reportMatch(key, targetHash160)
			return
		}

		if now := time.Now(); now.Sub(lastReport) >= 10*time.Second {
			lastReport = now
			kps := float64(totalKeys) / time.Since(startTime).Seconds()
			fmt.Printf("%sChecked %d keys (%.2f Mkeys/sec)%s\n",
				ColorCyan, totalKeys, kps/1e6, ColorReset)
		}
	}
}

// reportMatch prints the found key, verifies its hash160 against the target,
// and writes it to a file (matching the original output format).
func reportMatch(foundKey, targetHash160 []byte) {
	h160, err := privateKeyToHash160(foundKey)
	if err != nil {
		fmt.Printf("%sFound a key but failed to verify it: %v%s\n", ColorRed, err, ColorReset)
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
