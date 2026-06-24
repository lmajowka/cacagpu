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
	nLanes := ((1 << 20) / mult) * mult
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
