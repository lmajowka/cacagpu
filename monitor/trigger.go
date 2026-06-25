package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Target is the artifact written on detection and consumed by the kangaroo solver.
type Target struct {
	Puzzle  int    `json:"puzzle"`
	Address string `json:"address"`
	Pubkey  string `json:"pubkey"`
	Range   struct {
		Min string `json:"min"`
		Max string `json:"max"`
	} `json:"range"`
	BalanceSat int64  `json:"balance_sat"`
	SourceTxid string `json:"source_txid"`
	DetectedAt string `json:"detected_at"`
}

// writeTarget writes target_<puzzle>.json into outputDir and returns its path.
func writeTarget(outputDir string, t Target) (string, error) {
	if err := os.MkdirAll(outputDir, 0755); err != nil {
		return "", err
	}
	path := filepath.Join(outputDir, fmt.Sprintf("target_%d.json", t.Puzzle))
	b, err := json.MarshalIndent(t, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(path, b, 0600); err != nil {
		return "", err
	}
	return path, nil
}

// runHook runs hookCmd via "sh -c", passing targetPath. If hookCmd contains the
// "{target}" placeholder it is substituted; otherwise targetPath is appended as
// the final argument. An empty hookCmd is a no-op.
func runHook(hookCmd, targetPath string) error {
	if strings.TrimSpace(hookCmd) == "" {
		return nil
	}
	var cmdline string
	if strings.Contains(hookCmd, "{target}") {
		cmdline = strings.ReplaceAll(hookCmd, "{target}", targetPath)
	} else {
		cmdline = hookCmd + " " + targetPath
	}
	cmd := exec.Command("sh", "-c", cmdline)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func nowRFC3339() string { return time.Now().UTC().Format(time.RFC3339) }
