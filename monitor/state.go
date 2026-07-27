package main

import (
	"encoding/json"
	"os"
	"sort"
)

// State tracks which puzzles have already triggered, persisted to a JSON array of
// puzzle numbers so it survives restarts and never re-fires the hook.
type State struct {
	fired map[int]bool
	path  string
}

func loadState(path string) (*State, error) {
	s := &State{fired: map[int]bool{}, path: path}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil // empty state
		}
		return nil, err
	}
	var nums []int
	if err := json.Unmarshal(b, &nums); err != nil {
		return s, nil // corrupted -> start empty (idempotent re-scan)
	}
	for _, n := range nums {
		s.fired[n] = true
	}
	return s, nil
}

func (s *State) Has(num int) bool { return s.fired[num] }

func (s *State) Mark(num int) error {
	s.fired[num] = true
	nums := make([]int, 0, len(s.fired))
	for n := range s.fired {
		nums = append(nums, n)
	}
	sort.Ints(nums)
	b, err := json.Marshal(nums)
	if err != nil {
		return err
	}
	return os.WriteFile(s.path, b, 0600)
}
