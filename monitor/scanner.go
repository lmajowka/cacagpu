package main

import "log"

// Scanner runs detection passes over the puzzle set against a ChainSource.
type Scanner struct {
	Puzzles   []Puzzle
	Source    ChainSource
	State     *State
	OutputDir string
	HookCmd   string
}

// scanOnce runs one detection pass: for each not-yet-fired puzzle, if its address
// has balance > 0 AND has spent (pubkey exposed), extract+validate the pubkey,
// write the target, run the hook, and mark it fired. Per-puzzle errors are logged
// and skipped — the pass never aborts.
func (sc *Scanner) scanOnce() {
	for _, p := range sc.Puzzles {
		if sc.State.Has(p.Num) {
			continue
		}
		st, err := sc.Source.AddressStatus(p.Address)
		if err != nil {
			log.Printf("puzzle %d (%s): address status error: %v", p.Num, p.Address, err)
			continue
		}
		if st.BalanceSat <= 0 || !st.HasSpent {
			continue // not a Class-1 target
		}
		tx, err := sc.Source.SpendingTx(p.Address)
		if err != nil {
			log.Printf("puzzle %d (%s): spending tx error: %v", p.Num, p.Address, err)
			continue
		}
		pubkey, err := extractPubkey(tx, p.Address, p.Hash160)
		if err != nil {
			log.Printf("puzzle %d (%s): pubkey extraction failed: %v", p.Num, p.Address, err)
			continue
		}
		t := Target{
			Puzzle:     p.Num,
			Address:    p.Address,
			Pubkey:     pubkey,
			BalanceSat: st.BalanceSat,
			SourceTxid: tx.Txid,
			DetectedAt: nowRFC3339(),
		}
		t.Range.Min = p.Min
		t.Range.Max = p.Max
		path, err := writeTarget(sc.OutputDir, t)
		if err != nil {
			log.Printf("puzzle %d: write target failed: %v", p.Num, err)
			continue
		}
		log.Printf("TARGET puzzle %d: pubkey exposed, balance %d sat -> %s", p.Num, st.BalanceSat, path)
		if err := runHook(sc.HookCmd, path); err != nil {
			log.Printf("puzzle %d: hook failed: %v", p.Num, err)
		}
		if err := sc.State.Mark(p.Num); err != nil {
			log.Printf("puzzle %d: state mark failed: %v", p.Num, err)
		}
	}
}
