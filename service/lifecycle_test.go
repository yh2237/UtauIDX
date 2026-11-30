package service

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/speechpool"
	"github.com/yh2237/UtauIDX/vocoder"
)

type blockingWorld struct {
	serviceWorld
	started chan struct{}
	release chan struct{}
}

func (w *blockingWorld) Analyze(samples []float64, rate int, frameMS, threshold float64) ([]float64, []float64, []float64, int, error) {
	close(w.started)
	<-w.release
	return w.serviceWorld.Analyze(samples, rate, frameMS, threshold)
}

func blockedService(t *testing.T) (*Service, IndexSpec, *blockingWorld, string) {
	t.Helper()
	bank, entries := serviceFixture(t, 1)
	w := &blockingWorld{started: make(chan struct{}), release: make(chan struct{})}
	cache := t.TempDir()
	reversed := false
	s, err := New(Config{CacheDir: cache, World: w, Encoders: encoder.NewRegistry(&serviceEncoder{}), PoolMode: speechpool.PoolRawOnly, ReversedPool: &reversed})
	if err != nil {
		t.Fatal(err)
	}
	return s, IndexSpec{BankRoot: bank, Entries: entries}, w, cache
}

func awaitBuildStart(t *testing.T, w *blockingWorld) {
	t.Helper()
	select {
	case <-w.started:
	case <-time.After(5 * time.Second):
		t.Fatal("build did not enter WORLD analysis")
	}
}

func assertStillWaiting(t *testing.T, done <-chan struct{}) {
	t.Helper()
	select {
	case <-done:
		t.Fatal("operation returned before the build finished")
	case <-time.After(30 * time.Millisecond):
	}
}

func TestServiceCloseWaitsForBuildAndRejectsSubmissions(t *testing.T) {
	s, spec, w, _ := blockedService(t)
	h := s.submit(spec, false)
	awaitBuildStart(t, w)
	closed := make(chan struct{})
	go func() { _ = s.Close(); close(closed) }()
	assertStillWaiting(t, closed)
	close(w.release)
	<-closed
	if _, err := h.Wait(context.Background()); !errors.Is(err, context.Canceled) {
		t.Fatalf("build result: %v", err)
	}
	rejected := s.submit(spec, false)
	if _, err := rejected.Wait(context.Background()); !errors.Is(err, context.Canceled) {
		t.Fatalf("submission after close: %v", err)
	}
	if _, ok := s.jobs.Job(rejected.ID); ok {
		t.Fatal("rejected submission was queued")
	}
}

func TestDeleteIndexWaitsForBuild(t *testing.T) {
	s, spec, w, cache := blockedService(t)
	defer s.Close()
	source, err := sourceKey(spec.Entries)
	if err != nil {
		t.Fatal(err)
	}
	key := cacheKey(spec, source, s.cfg.Encoders.List(), speechpool.PoolRawOnly, *s.cfg.ReversedPool)
	h := s.submit(spec, false)
	awaitBuildStart(t, w)
	deleted := make(chan struct{})
	var deleteErr error
	go func() { _, deleteErr = s.DeleteIndex(key + ".utsp"); close(deleted) }()
	assertStillWaiting(t, deleted)
	close(w.release)
	<-deleted
	if deleteErr != nil {
		t.Fatal(deleteErr)
	}
	if _, err := h.Wait(context.Background()); !errors.Is(err, context.Canceled) {
		t.Fatalf("build result: %v", err)
	}
	if _, err := os.Stat(filepath.Join(cache, key+".utsp")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("index file was resurrected: %v", err)
	}
	s.indexMu.Lock()
	_, present := s.indexes[key]
	s.indexMu.Unlock()
	if present {
		t.Fatal("index was resurrected in memory")
	}
}

func TestQueryFeaturesDimsAreIsolatedFromWarp(t *testing.T) {
	enc := &serviceEncoder{}
	s := &Service{cfg: Config{Encoders: encoder.NewRegistry(enc)}}
	idx := &index.Index{Header: index.Header{Channels: []index.ChannelMeta{{ID: enc.ID(), Dims: enc.Dims()}}}}
	req := ConvertRequest{Audio: make([]float64, 6400), SampleRate: encoder.SampleRate, QueryKey: "same", Warp: func(_ map[string][]float32, dims map[string]int, _ *vocoder.ReferenceAnalysis) {
		dims[enc.ID()] = 999
	}}
	for attempt := 0; attempt < 2; attempt++ {
		channels, dims, _, err := s.queryFeatures(idx, req)
		if err != nil || dims[enc.ID()] != enc.Dims() {
			t.Fatalf("attempt %d: dims=%v, err=%v", attempt, dims, err)
		}
		req.Warp(channels, dims, nil)
		if s.queries[0].dims[enc.ID()] != enc.Dims() {
			t.Fatal("Warp changed cached dimensions")
		}
	}
	if enc.calls.Load() != 1 {
		t.Fatalf("query cache missed: %d encoder calls", enc.calls.Load())
	}
}
