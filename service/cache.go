package service

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/yh2237/UtauIDX/index"
)

// ListIndexes reads index metadata without loading frame payloads.
func ListIndexes(dir string) ([]IndexInfo, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return []IndexInfo{}, nil
		}
		return nil, err
	}
	result := make([]IndexInfo, 0)
	for _, entry := range entries {
		if !entry.Type().IsRegular() || !strings.EqualFold(filepath.Ext(entry.Name()), ".utsp") {
			continue
		}
		path := filepath.Join(dir, entry.Name())
		h, err := index.ReadHeader(path)
		stale := false
		if err != nil {
			// ReadHeader rejects old versions. Recover only their metadata from
			// the length-prefixed JSON header; never read the payload.
			h, err = readOldHeader(path)
			if err != nil || h.Version == index.Version {
				continue
			}
			stale = true
		}
		stat, err := entry.Info()
		if err != nil {
			return nil, err
		}
		models := make([]string, len(h.Channels))
		for i, ch := range h.Channels {
			models[i] = ch.ID
		}
		info := IndexInfo{
			Name: entry.Name(), Path: path, Voicebank: filepath.Base(h.Source),
			Source: h.Source, CacheKey: h.CacheKey, Color: h.Color, Tone: h.Tone,
			PoolMode: h.PoolMode, Reversed: h.Reversed, C35: h.C35,
			Frames: h.Frames, Files: len(h.Files), Model: strings.Join(models, ","),
			Version: h.Version, SizeBytes: stat.Size(), ModifiedMS: stat.ModTime().UnixMilli(),
			CreatedAtUnix: h.CreatedAtUnix, BuildDurationMS: h.BuildDurationMS,
			Stale: stale,
		}
		if info.Voicebank == "." || info.Voicebank == string(filepath.Separator) {
			info.Voicebank = strings.TrimSuffix(info.Name, filepath.Ext(info.Name))
		}
		if stale {
			info.StaleReason = "version"
		}
		result = append(result, info)
	}
	sort.Slice(result, func(i, j int) bool {
		a, b := result[i], result[j]
		for k, v := range []string{a.Voicebank, a.Color, a.Tone, a.Name} {
			other := []string{b.Voicebank, b.Color, b.Tone, b.Name}[k]
			if v != other {
				return v < other
			}
		}
		return false
	})
	return result, nil
}

func readOldHeader(path string) (index.Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return index.Header{}, err
	}
	defer f.Close()
	var prefix [8]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return index.Header{}, err
	}
	if string(prefix[:4]) != index.Magic {
		return index.Header{}, fmt.Errorf("invalid magic")
	}
	n := binary.LittleEndian.Uint32(prefix[4:])
	if n == 0 || n > 1<<26 {
		return index.Header{}, fmt.Errorf("invalid header length")
	}
	data := make([]byte, n)
	if _, err := io.ReadFull(f, data); err != nil {
		return index.Header{}, err
	}
	var h index.Header
	err = json.Unmarshal(data, &h)
	return h, err
}

type CleanupPolicy struct {
	PartRetention time.Duration
	PartMaxBytes  int64
	IndexMaxBytes int64
	IndexMaxFiles int
}

func (p CleanupPolicy) defaults() CleanupPolicy {
	if p.PartRetention <= 0 {
		p.PartRetention = 30 * 24 * time.Hour
	}
	if p.PartMaxBytes <= 0 {
		p.PartMaxBytes = 4 << 30
	}
	if p.IndexMaxBytes <= 0 {
		p.IndexMaxBytes = 6 << 30
	}
	if p.IndexMaxFiles <= 0 {
		p.IndexMaxFiles = 24
	}
	return p
}

type CleanupResult struct {
	Indexes int
	Parts   int
	Bytes   int64
}

func (r CleanupResult) Summary() string {
	return fmt.Sprintf("removed %d indexes, %d parts, %d bytes", r.Indexes, r.Parts, r.Bytes)
}

type cacheFile struct {
	path string
	size int64
	mod  time.Time
}

func Cleanup(dir string, policy ...CleanupPolicy) (CleanupResult, error) {
	if dir == "" {
		return CleanupResult{}, nil
	}
	p := CleanupPolicy{}.defaults()
	if len(policy) > 0 {
		p = policy[0].defaults()
	}
	var result CleanupResult
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return CleanupResult{}, nil
		}
		return result, err
	}
	var valid []cacheFile
	remove := func(path string, size int64, part bool) error {
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return err
		}
		result.Bytes += size
		if part {
			result.Parts++
		} else {
			result.Indexes++
		}
		return nil
	}
	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			continue
		}
		name := entry.Name()
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".utsp" && ext != ".idx" {
			continue
		}
		stat, err := entry.Info()
		if err != nil {
			return result, err
		}
		path := filepath.Join(dir, name)
		if ext == ".idx" {
			if err := remove(path, stat.Size(), false); err != nil {
				return result, err
			}
			continue
		}
		if _, err := index.ReadHeader(path); err != nil {
			if err := remove(path, stat.Size(), false); err != nil {
				return result, err
			}
			continue
		}
		valid = append(valid, cacheFile{path, stat.Size(), stat.ModTime()})
	}
	sort.Slice(valid, func(i, j int) bool {
		if valid[i].mod.Equal(valid[j].mod) {
			return valid[i].path < valid[j].path
		}
		return valid[i].mod.After(valid[j].mod)
	})
	var total int64
	for i, file := range valid {
		if i >= p.IndexMaxFiles || total+file.size > p.IndexMaxBytes {
			if err := remove(file.path, file.size, false); err != nil {
				return result, err
			}
		} else {
			total += file.size
		}
	}
	cutoff := time.Now().Add(-p.PartRetention)
	partsDir := filepath.Join(dir, "parts")
	var parts []cacheFile
	if _, err := os.Stat(partsDir); err == nil {
		err = filepath.WalkDir(partsDir, func(path string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if !entry.Type().IsRegular() {
				return nil
			}
			ext := strings.ToLower(filepath.Ext(entry.Name()))
			if ext != ".world" && ext != ".chan" && ext != ".part" {
				return nil
			}
			stat, err := entry.Info()
			if err != nil {
				return err
			}
			if stat.ModTime().Before(cutoff) {
				return remove(path, stat.Size(), true)
			}
			parts = append(parts, cacheFile{path, stat.Size(), stat.ModTime()})
			return nil
		})
		if err != nil {
			return result, err
		}
	} else if !os.IsNotExist(err) {
		return result, err
	}
	sort.Slice(parts, func(i, j int) bool {
		if parts[i].mod.Equal(parts[j].mod) {
			return parts[i].path < parts[j].path
		}
		return parts[i].mod.After(parts[j].mod)
	})
	total = 0
	for _, file := range parts {
		if total+file.size > p.PartMaxBytes {
			if err := remove(file.path, file.size, true); err != nil {
				return result, err
			}
		} else {
			total += file.size
		}
	}
	babbleDir := filepath.Join(dir, "babble")
	babbleEntries, err := os.ReadDir(babbleDir)
	if err != nil && !os.IsNotExist(err) {
		return result, err
	}
	for _, entry := range babbleEntries {
		if !entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
			continue
		}
		bpath := filepath.Join(babbleDir, entry.Name())
		stat, err := os.Lstat(filepath.Join(bpath, "babble_summary.json"))
		if os.IsNotExist(err) {
			stat, err = entry.Info()
		}
		if err != nil {
			return result, err
		}
		if stat.ModTime().Before(cutoff) {
			var size int64
			_ = filepath.WalkDir(bpath, func(_ string, ent fs.DirEntry, walkErr error) error {
				if walkErr == nil && ent.Type().IsRegular() {
					if info, infoErr := ent.Info(); infoErr == nil {
						size += info.Size()
					}
				}
				return nil
			})
			if err := os.RemoveAll(bpath); err != nil {
				return result, err
			}
			result.Parts++
			result.Bytes += size
		}
	}
	return result, nil
}

func ValidateIndexName(name string) error {
	if name == "" || name == "." || name == ".." || strings.ContainsAny(name, `/\:`) || !strings.EqualFold(filepath.Ext(name), ".utsp") {
		return fmt.Errorf("invalid index name %q", name)
	}
	return nil
}

func RemoveIndexFile(dir, name string) (bool, error) {
	if err := ValidateIndexName(name); err != nil {
		return false, err
	}
	path := filepath.Join(dir, name)
	stat, err := os.Lstat(path)
	if os.IsNotExist(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if !stat.Mode().IsRegular() {
		return false, fmt.Errorf("index is not a regular file: %s", path)
	}
	if err := os.Remove(path); err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}
