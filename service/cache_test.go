package service

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/yh2237/UtauIDX/index"
)

func writeHeader(t *testing.T, dir, name string, h index.Header) string {
	t.Helper()
	data, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8+len(data))
	copy(buf, index.Magic)
	binary.LittleEndian.PutUint32(buf[4:], uint32(len(data)))
	copy(buf[8:], data)
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func testHeader() index.Header {
	return index.Header{Version: index.Version, SampleRate: 16000, FFTSize: 128, APBands: 1, Frames: 2,
		Source: filepath.Join("banks", "Singer"), CacheKey: "key", Color: "bright", Tone: "C4", PoolMode: "raw_only",
		Reversed: true, C35: 3.5, CreatedAtUnix: 123, BuildDurationMS: 456,
		Files: []index.FileEntry{{Path: "a.wav"}}, Channels: []index.ChannelMeta{{ID: "model", Dims: 2}}}
}

func TestListIndexes(t *testing.T) {
	dir := t.TempDir()
	h := testHeader()
	writeHeader(t, dir, "b.utsp", h)
	h.Version++
	writeHeader(t, dir, "a.utsp", h)
	if err := os.WriteFile(filepath.Join(dir, "bad.utsp"), []byte("bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := ListIndexes(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Name != "a.utsp" || !got[0].Stale || got[0].StaleReason != "version" || got[1].Stale {
		t.Fatalf("indexes: %+v", got)
	}
	if got[1].Voicebank != "Singer" || got[1].Model != "model" || got[1].Frames != 2 || got[1].Files != 1 || got[1].CacheKey != "key" || got[1].BuildDurationMS != 456 {
		t.Fatalf("metadata: %+v", got[1])
	}
}

func TestMissingCacheDirectory(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "missing")
	indexes, err := ListIndexes(dir)
	if err != nil || indexes == nil || len(indexes) != 0 {
		t.Fatalf("ListIndexes = %v, %v", indexes, err)
	}
	for _, path := range []string{"", dir} {
		result, err := Cleanup(path)
		if err != nil || result != (CleanupResult{}) {
			t.Fatalf("Cleanup(%q) = %+v, %v", path, result, err)
		}
	}
}

func TestCleanup(t *testing.T) {
	dir := t.TempDir()
	h := testHeader()
	old := writeHeader(t, dir, "old.utsp", h)
	newer := writeHeader(t, dir, "new.utsp", h)
	h.Version++
	writeHeader(t, dir, "version.utsp", h)
	for _, name := range []string{"bad.utsp", "legacy.idx"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("bad"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	parts := filepath.Join(dir, "parts")
	if err := os.Mkdir(parts, 0o700); err != nil {
		t.Fatal(err)
	}
	shard := filepath.Join(parts, "ab")
	if err := os.Mkdir(shard, 0o700); err != nil {
		t.Fatal(err)
	}
	partOld := filepath.Join(shard, "old.world")
	partNew := filepath.Join(shard, "new.chan")
	for _, path := range []string{partOld, partNew} {
		if err := os.WriteFile(path, []byte("data"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	ancient := time.Now().Add(-40 * 24 * time.Hour)
	if err := os.Chtimes(partOld, ancient, ancient); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(old, ancient, ancient); err != nil {
		t.Fatal(err)
	}
	result, err := Cleanup(dir, CleanupPolicy{IndexMaxFiles: 1, PartRetention: 30 * 24 * time.Hour, PartMaxBytes: 1})
	if err != nil {
		t.Fatal(err)
	}
	if result.Indexes != 4 || result.Parts != 2 {
		t.Fatalf("cleanup: %+v", result)
	}
	if _, err := os.Stat(newer); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{old, partOld, partNew} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("%s remains: %v", path, err)
		}
	}
}

func TestRemoveIndexFile(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"", "../x.utsp", `x\y.utsp`, "x.idx"} {
		if err := ValidateIndexName(name); err == nil {
			t.Errorf("accepted %q", name)
		}
	}
	path := filepath.Join(dir, "x.utsp")
	if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if ok, err := RemoveIndexFile(dir, "x.utsp"); !ok || err != nil {
		t.Fatalf("remove: %v, %v", ok, err)
	}
	if ok, err := RemoveIndexFile(dir, "x.utsp"); ok || err != nil {
		t.Fatalf("missing: %v, %v", ok, err)
	}
	if err := os.Mkdir(filepath.Join(dir, "folder.utsp"), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := RemoveIndexFile(dir, "folder.utsp"); err == nil {
		t.Fatal("accepted directory")
	}
}
