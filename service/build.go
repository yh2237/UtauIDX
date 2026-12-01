package service

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/yh2237/UtauIDX/atomicfile"
	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/speechpool"
)

func jobKey(spec IndexSpec, mode speechpool.PoolMode, reversed bool) string {
	return fmt.Sprintf("%s|%s|%s|%s|%t", filepath.Clean(spec.BankRoot), spec.Color, spec.Tone, mode, reversed)
}

func sourceKey(entries []speechpool.Entry) (string, error) {
	entries = append([]speechpool.Entry(nil), entries...)
	sort.Slice(entries, func(i, j int) bool { return entries[i].Path < entries[j].Path })
	h := sha256.New()
	for _, entry := range entries {
		stat, err := os.Stat(entry.Path)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(h, "%s\x00%d\x00%d\x00%s\x00%t\x00", filepath.Clean(entry.Path), stat.Size(), stat.ModTime().UnixNano(), entry.Layer, entry.Reversed)
		for _, region := range entry.Regions {
			fmt.Fprintf(h, "%g,%g;", region.Offset, region.Blank)
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:24], nil
}

func cacheKey(spec IndexSpec, source string, models []encoder.Encoder, mode speechpool.PoolMode, reversed bool) string {
	h := sha256.New()
	fmt.Fprintf(h, "hybrid-v3\x00%s\x00%s\x00%s\x00%s\x00%s\x00%t", filepath.Clean(spec.BankRoot), spec.Color, spec.Tone, source, mode, reversed)
	for _, model := range models {
		fmt.Fprintf(h, "\x00%s:%d", model.ID(), model.Dims())
	}
	return hex.EncodeToString(h.Sum(nil))[:24]
}

func babbleCacheKey(bankRoot, source string) string {
	var otoPaths []string
	_ = filepath.WalkDir(bankRoot, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if strings.EqualFold(d.Name(), "oto.ini") {
			otoPaths = append(otoPaths, path)
		}
		return nil
	})
	if len(otoPaths) == 0 {
		return source
	}
	sort.Strings(otoPaths)
	h := sha256.New()
	fmt.Fprintf(h, "%s\x00", source)
	for _, p := range otoPaths {
		if st, err := os.Stat(p); err == nil {
			rel, err := filepath.Rel(bankRoot, p)
			if err != nil {
				rel = p
			}
			fmt.Fprintf(h, "%s\x00%d\x00%d\x00", filepath.ToSlash(rel), st.Size(), st.ModTime().UnixNano())
		}
	}
	return hex.EncodeToString(h.Sum(nil))[:24]
}

func validCached(idx *index.Index, source, key string, models []encoder.Encoder) bool {
	if idx == nil || idx.Source != source || idx.CacheKey != key {
		return false
	}
	for _, model := range models {
		if idx.ChannelDims(model.ID()) != model.Dims() {
			return false
		}
	}
	return true
}

type buildSource struct {
	files     []speechpool.Entry
	profile   speechpool.BankProfile
	scanErr   error
	source    string
	sourceErr error
}

func stageFraction(done, total int) float64 {
	if total <= 0 {
		return 0
	}
	return float64(min(max(done, 0), total)) / float64(total)
}

func (s *Service) build(ctx context.Context, spec IndexSpec, force bool, mode speechpool.PoolMode, reversed bool, input buildSource, report func(Stage, int, int, float64)) (JobOutcome, error) {
	var out JobOutcome
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if spec.BankRoot == "" {
		return out, fmt.Errorf("service: empty voicebank root")
	}
	files := input.files
	if input.scanErr != nil && len(files) == 0 {
		return out, input.scanErr
	}
	report(StageScan, 0, len(files), 0)
	if input.sourceErr != nil {
		return out, input.sourceErr
	}
	source := input.source
	models := s.cfg.Encoders.List()
	key := cacheKey(spec, source, models, mode, reversed)
	out.CacheKey = key
	path := filepath.Join(s.cfg.CacheDir, key+".utsp")
	report(StageScan, len(files), len(files), 0.02)
	if !force {
		s.indexMu.Lock()
		cached := s.indexes[key]
		s.indexMu.Unlock()
		if validCached(cached, filepath.Clean(spec.BankRoot), key, models) {
			report(StageWrite, 1, 1, 1)
			out.Logs = append(out.Logs, "index loaded from memory cache")
			out.Index, out.ResolvedMode, out.Reversed, out.C35, out.FromCache = cached, speechpool.PoolMode(cached.PoolMode), cached.Reversed, cached.C35, true
			return out, nil
		}
		if s.cfg.CacheDir != "" {
			if idx, err := index.Load(path); err == nil && validCached(idx, filepath.Clean(spec.BankRoot), key, models) {
				report(StageWrite, 1, 1, 1)
				out.Logs = append(out.Logs, "index loaded from disk cache")
				now := time.Now()
				_ = os.Chtimes(path, now, now)
				s.indexMu.Lock()
				if err := ctx.Err(); err != nil {
					s.indexMu.Unlock()
					return out, err
				}
				s.indexes[key] = idx
				s.indexMu.Unlock()
				out.Index, out.ResolvedMode, out.Reversed, out.C35, out.FromCache = idx, speechpool.PoolMode(idx.PoolMode), idx.Reversed, idx.C35, true
				return out, nil
			}
		}
	}
	if s.cfg.CacheDir != "" {
		result, err := s.Cleanup()
		if err != nil {
			out.Logs = append(out.Logs, "cache cleanup: "+err.Error())
		} else {
			out.Logs = append(out.Logs, "cache cleanup: "+result.Summary())
		}
	}
	var parts *index.PartCache
	if s.cfg.CacheDir != "" && !s.cfg.DisablePartCache {
		parts = index.OpenPartCache(filepath.Join(s.cfg.CacheDir, "parts"))
	}
	profile, scanErr := input.profile, input.scanErr
	canGenerate := scanErr == nil && profile.UsableUnits >= 4 && s.cfg.Renderer != nil
	if scanErr == nil {
		for i := range files {
			if files[i].Layer == speechpool.LayerRaw {
				files[i].Penalty = speechpool.CleanFilePenalty(files[i].Path, profile.IsSmallJPCV)
			}
		}
	}
	effective, useReversed := mode, reversed
	mainStart := 0.02
	if mode == speechpool.PoolAuto {
		c35, _, err := index.EstimateC35(ctx, files, s.cfg.World, parts, 0, func(done, total int) { report(StageAnalyze, done, total, 0.02+0.10*stageFraction(done, total)) })
		if err != nil {
			return out, err
		}
		report(StageClassify, 1, 1, 0.14)
		mainStart = 0.14
		if c35 > s.cfg.SineC35Threshold {
			useReversed = false
			out.Logs = append(out.Logs, fmt.Sprintf("sinusoidal bank (C35 %.3f); reversed pool disabled", c35))
			if canGenerate {
				effective = speechpool.PoolBabbleOnly
			} else {
				effective = speechpool.PoolRawOnly
			}
		} else if canGenerate {
			out.Logs = append(out.Logs, fmt.Sprintf("normal bank (C35 %.3f)", c35))
			rawFrames, p90 := speechpool.MeasureEntries(files)
			profile.P90SpanMS = p90
			effective = speechpool.ResolvePoolMode(mode, profile, rawFrames, c35)
		} else {
			effective = speechpool.PoolRawOnly
		}
	} else if effective != speechpool.PoolRawOnly && !canGenerate {
		effective = speechpool.PoolRawOnly
	}
	pool := files
	if effective != speechpool.PoolRawOnly {
		s.babbleMu.Lock()
		babble, err := s.babbleEntries(ctx, spec.BankRoot, source, files, func(stage Stage, done, total int) {
			report(stage, done, total, 0.14+0.26*stageFraction(done, total))
		})
		s.babbleMu.Unlock()
		if err != nil {
			return out, err
		}
		mainStart = 0.40
		report(StageBabble, 1, 1, mainStart)
		if effective == speechpool.PoolMerge {
			pool = append(pool, babble...)
		} else {
			pool = babble
		}
	}
	if useReversed {
		pool = speechpool.WithReversed(pool)
	}
	out.Logs = append(out.Logs, fmt.Sprintf("building %s pool with %d recordings", effective, len(pool)))
	var progressMu sync.Mutex
	analyzeFrac, encodeFrac := 0.0, 0.0
	report(StageAnalyze, 0, len(pool), mainStart)
	idx, err := index.BuildContext(ctx, pool, s.cfg.World, models, index.BuildOptions{
		Source: filepath.Clean(spec.BankRoot), CacheKey: key, Color: spec.Color, Tone: spec.Tone,
		PoolMode: string(effective), Reversed: useReversed, Cache: parts,
		StageProgress: func(stage string, done, total int) {
			progressMu.Lock()
			defer progressMu.Unlock()
			if stage == "analyze" {
				analyzeFrac = stageFraction(done, total)
				report(StageAnalyze, done, total, mainStart+(0.98-mainStart)*(0.30*analyzeFrac+0.70*encodeFrac))
			} else if stage == "encode" {
				encodeFrac = stageFraction(done, total)
				report(StageEncode, done, total, mainStart+(0.98-mainStart)*(0.30*analyzeFrac+0.70*encodeFrac))
			}
		},
	})
	if err != nil {
		return out, err
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	report(StageWrite, 0, 1, 0.98)
	if s.cfg.CacheDir != "" {
		if err := os.MkdirAll(s.cfg.CacheDir, 0o755); err != nil {
			return out, err
		}
		if err := ctx.Err(); err != nil {
			return out, err
		}
		if err := idx.Save(path); err != nil {
			return out, err
		}
	}
	report(StageWrite, 1, 1, 1)
	s.indexMu.Lock()
	if err := ctx.Err(); err != nil {
		s.indexMu.Unlock()
		return out, err
	}
	s.indexes[key] = idx
	s.indexMu.Unlock()
	out.Index, out.ResolvedMode, out.Reversed, out.C35 = idx, effective, useReversed, idx.C35
	return out, nil
}

type hybridBabbleManifest struct {
	World speechpool.BabbleSummary `json:"world"`
	OLA   speechpool.BabbleSummary `json:"ola"`
	Files []string                 `json:"files,omitempty"` // legacy single-lane compatibility
}

func (s *Service) babbleEntries(ctx context.Context, bankRoot, source string, files []speechpool.Entry, report func(Stage, int, int)) ([]speechpool.Entry, error) {
	bkey := babbleCacheKey(bankRoot, source)
	dir := filepath.Join(s.cfg.CacheDir, "babble", "oto-babble-v3-"+bkey)
	if s.cfg.CacheDir == "" {
		dir = filepath.Join(bankRoot, ".utauidx-babble-v3-"+bkey)
	}
	summaryPath := filepath.Join(dir, "babble_summary.json")
	if data, err := os.ReadFile(summaryPath); err == nil {
		var manifest hybridBabbleManifest
		if json.Unmarshal(data, &manifest) == nil {
			if len(manifest.World.Files) > 0 || len(manifest.OLA.Files) > 0 {
				if allFilesExist(manifest.World.Files) && allFilesExist(manifest.OLA.Files) {
					return hybridBabbleEntries(manifest.World.Files, manifest.OLA.Files), nil
				}
			} else if len(manifest.Files) > 0 && allFilesExist(manifest.Files) {
				return babbleFileEntries(manifest.Files, speechpool.LayerBabble), nil
			}
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	paths := make([]string, 0, len(files))
	for _, file := range files {
		if !file.Reversed {
			paths = append(paths, file.Path)
		}
	}
	worldSummary, err := speechpool.GenerateBabble(ctx, speechpool.BabbleOptions{
		BankDir: bankRoot, World: s.cfg.World, Renderer: s.cfg.Renderer, OutDir: dir,
		TargetSec: 90, Seed: 42, SourcePaths: paths,
		Progress: func(done, total int) { report(StageBabble, done, max(1, total*2)) },
	})
	if err != nil {
		return nil, err
	}
	olaSummary, err := speechpool.GenerateOLABabble(ctx, speechpool.BabbleOptions{
		BankDir: bankRoot, OutDir: dir,
		TargetSec: 90, Seed: 137, SourcePaths: paths,
		Progress: func(done, total int) { report(StageBabble, total+done, max(1, total*2)) },
	})
	if err != nil {
		return nil, err
	}
	manifest := hybridBabbleManifest{World: worldSummary, OLA: olaSummary}
	if err := atomicfile.Write(summaryPath, func(w io.Writer) error { return json.NewEncoder(w).Encode(manifest) }); err != nil {
		return nil, err
	}
	return hybridBabbleEntries(worldSummary.Files, olaSummary.Files), nil
}

func allFilesExist(paths []string) bool {
	for _, file := range paths {
		if _, err := os.Stat(file); err != nil {
			return false
		}
	}
	return true
}

func hybridBabbleEntries(worldPaths, olaPaths []string) []speechpool.Entry {
	entries := make([]speechpool.Entry, 0, len(worldPaths)+len(olaPaths))
	entries = append(entries, babbleFileEntries(worldPaths, speechpool.LayerBabble)...)
	entries = append(entries, babbleFileEntries(olaPaths, speechpool.LayerOLABabble)...)
	return entries
}

func babbleFileEntries(paths []string, layer speechpool.Layer) []speechpool.Entry {
	entries := make([]speechpool.Entry, 0, len(paths))
	for _, path := range paths {
		if strings.EqualFold(filepath.Ext(path), ".wav") {
			entries = append(entries, speechpool.Entry{Path: path, Layer: layer})
		}
	}
	return entries
}
