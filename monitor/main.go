package main

import (
	"flag"
	"log"
	"time"
)

func main() {
	hash160Path := flag.String("hash160s", "data/hash160s.json", "path to hash160s.json")
	rangesPath := flag.String("ranges", "data/ranges.json", "path to ranges.json")
	apiBase := flag.String("api", "https://mempool.space/api", "mempool.space API base URL")
	hookCmd := flag.String("hook", "", "command run on detection ('{target}' placeholder, else target path appended)")
	outputDir := flag.String("out", "targets", "directory for target_<puzzle>.json files")
	statePath := flag.String("state", "monitor_state.json", "path to persisted fired-state file")
	interval := flag.Duration("interval", 10*time.Minute, "scan interval")
	flag.Parse()

	puzzles, err := loadPuzzles(*hash160Path, *rangesPath)
	if err != nil {
		log.Fatalf("load puzzles: %v", err)
	}
	state, err := loadState(*statePath)
	if err != nil {
		log.Fatalf("load state: %v", err)
	}
	sc := &Scanner{
		Puzzles:   puzzles,
		Source:    NewMempoolSpaceSource(*apiBase),
		State:     state,
		OutputDir: *outputDir,
		HookCmd:   *hookCmd,
	}
	log.Printf("monitor: %d puzzles, scanning every %s via %s", len(puzzles), *interval, *apiBase)
	sc.scanOnce() // immediate scan at startup
	ticker := time.NewTicker(*interval)
	defer ticker.Stop()
	for range ticker.C {
		sc.scanOnce()
	}
}
