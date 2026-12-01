package service

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/speechpool"
	"github.com/yh2237/audiodsp/wav"
)

type serviceWorld struct {
	calls atomic.Int32
	spike bool
}

func (w *serviceWorld) Analyze(samples []float64, rate int, frameMS, threshold float64) ([]float64, []float64, []float64, int, error) {
	w.calls.Add(1)
	const fft = 128
	rows := len(samples) * 1000 / (rate * int(frameMS))
	f0, sp, ap := make([]float64, rows), make([]float64, rows*65), make([]float64, rows*65)
	for row := range f0 {
		f0[row] = 200
		for bin := 0; bin < 65; bin++ {
			v := 1.0
			if w.spike {
				v = math.Exp(12 * math.Cos(float64(bin)*0.65))
			}
			sp[row*65+bin], ap[row*65+bin] = v, 0.2
		}
	}
	return f0, sp, ap, fft, nil
}

func (*serviceWorld) Synthesize(f0, spectrum, ap []float64, fft, rate int, frameMS float64) ([]float64, error) {
	return make([]float64, max(1, len(f0)*rate/200)), nil
}

type serviceEncoder struct {
	calls    atomic.Int32
	rawCalls atomic.Int32
}

func (*serviceEncoder) ID() string       { return "fake" }
func (*serviceEncoder) Dims() int        { return 4 }
func (*serviceEncoder) FrameMS() float64 { return 20 }
func (e *serviceEncoder) Extract(samples []float32) ([]float32, int, error) {
	e.calls.Add(1)
	if len(samples) < 100 {
		return nil, 0, fmt.Errorf("short audio")
	}
	frames := len(samples) / 320
	values := make([]float32, frames*4)
	for i := range values {
		values[i] = float32(i%7 + 1)
	}
	return values, frames, nil
}

type serviceRenderer struct{}

func (*serviceRenderer) RenderPhrase(context.Context, speechpool.BabblePhrase) ([]float64, error) {
	return make([]float64, 8000), nil
}

func writeServiceWAV(t *testing.T, dir, name string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	pcm := &wav.PCM{SampleRate: 16000, Channels: 1, Data: make([]int16, 6400)}
	for i := range pcm.Data {
		pcm.Data[i] = 2000
	}
	if err := wav.WriteFile(path, pcm); err != nil {
		t.Fatal(err)
	}
	return path
}

func serviceFixture(t *testing.T, count int) (string, []speechpool.Entry) {
	t.Helper()
	dir := t.TempDir()
	var oto strings.Builder
	entries := make([]speechpool.Entry, count)
	for i := range entries {
		name := fmt.Sprintf("unit%d.wav", i)
		entries[i] = speechpool.Entry{Path: writeServiceWAV(t, dir, name), Layer: speechpool.LayerRaw}
		fmt.Fprintf(&oto, "%s=a%d,0,200,0,80,40\n", name, i)
	}
	if err := os.WriteFile(filepath.Join(dir, "oto.ini"), []byte(oto.String()), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir, entries
}

func TestServiceEnsureConvertSnapshotDelete(t *testing.T) {
	bank, entries := serviceFixture(t, 1)
	world, enc := &serviceWorld{}, &serviceEncoder{}
	cache := t.TempDir()
	s, err := New(Config{CacheDir: cache, World: world, Encoders: encoder.NewRegistry(enc), PoolMode: speechpool.PoolRawOnly})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	spec := IndexSpec{BankRoot: bank, Entries: entries}
	idx, err := s.EnsureIndex(context.Background(), spec, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if idx.Frames == 0 {
		t.Fatal("empty index")
	}
	req := ConvertRequest{Index: spec, Audio: make([]float64, 6400), SampleRate: 16000, QueryKey: "reference"}
	result, err := s.Convert(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Audio) == 0 || len(result.F0) == 0 || result.Header.CacheKey != idx.CacheKey {
		t.Fatalf("bad result: %+v", result.Header)
	}
	snapshot := s.Snapshot()
	if len(snapshot.Jobs) != 1 || len(snapshot.Indexes) != 1 || snapshot.Revision == 0 {
		t.Fatalf("snapshot: %+v", snapshot)
	}
	ok, err := s.DeleteIndex(idx.CacheKey + ".utsp")
	if err != nil || !ok {
		t.Fatalf("delete: %v, %v", ok, err)
	}
	if len(s.Snapshot().Indexes) != 0 {
		t.Fatal("index remains")
	}
}

func TestServiceAutoPartCacheReusesForwardWorld(t *testing.T) {
	bank, entries := serviceFixture(t, 1)
	world := &serviceWorld{}
	no := false
	s, err := New(Config{CacheDir: t.TempDir(), World: world, Encoders: encoder.NewRegistry(&serviceEncoder{}), ReversedPool: &no})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	idx, err := s.EnsureIndex(context.Background(), IndexSpec{BankRoot: bank, Entries: entries}, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if idx.PoolMode != string(speechpool.PoolRawOnly) || world.calls.Load() != 1 {
		t.Fatalf("mode=%s WORLD calls=%d", idx.PoolMode, world.calls.Load())
	}
}

func TestServiceAutoSineSkipsRawEncoderAndReversal(t *testing.T) {
	bank, entries := serviceFixture(t, 4)
	world, enc := &serviceWorld{spike: true}, &serviceEncoder{}
	cache := t.TempDir()
	s, err := New(Config{CacheDir: cache, World: world, Renderer: &serviceRenderer{}, Encoders: encoder.NewRegistry(enc)})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	source, err := sourceKey(entries)
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(cache, "babble", "oto-babble-v3-"+babbleCacheKey(bank, source))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	babble := writeServiceWAV(t, dir, "babble.wav")
	data, _ := json.Marshal(speechpool.BabbleSummary{Files: []string{babble}})
	if err := os.WriteFile(filepath.Join(dir, "babble_summary.json"), data, 0o600); err != nil {
		t.Fatal(err)
	}
	idx, err := s.EnsureIndex(context.Background(), IndexSpec{BankRoot: bank, Entries: entries}, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if idx.PoolMode != string(speechpool.PoolBabbleOnly) || idx.Reversed {
		t.Fatalf("mode=%s reversed=%t c35=%g", idx.PoolMode, idx.Reversed, idx.C35)
	}
	if enc.calls.Load() != 1 || len(idx.Files) != 1 || idx.Files[0].Layer != speechpool.LayerBabble {
		t.Fatalf("encoder calls=%d files=%+v", enc.calls.Load(), idx.Files)
	}
}

func TestServiceBuildProgressMonotonicAcrossStages(t *testing.T) {
	bank, entries := serviceFixture(t, 4)
	s, err := New(Config{CacheDir: t.TempDir(), World: &serviceWorld{}, Encoders: encoder.NewRegistry(&serviceEncoder{})})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	spec := IndexSpec{BankRoot: bank, Entries: entries}
	_, profile, scanErr := speechpool.ScanRawVoicebank(bank)
	if scanErr != nil {
		t.Fatal(scanErr)
	}
	source, err := sourceKey(entries)
	if err != nil {
		t.Fatal(err)
	}
	var handle *JobHandle
	ready := make(chan struct{})
	var previous float64
	stages := map[Stage]bool{}
	handle = s.jobs.SubmitWithProgress("progress-test", Job{}, false, func(ctx context.Context, report func(Stage, int, int, float64)) (JobOutcome, error) {
		<-ready
		return s.build(ctx, spec, false, speechpool.PoolAuto, false, buildSource{entries, profile, nil, source, nil}, func(stage Stage, done, total int, overall float64) {
			report(stage, done, total, overall)
			job, ok := s.jobs.Job(handle.ID)
			if !ok {
				t.Error("job disappeared")
				return
			}
			if job.Stage != stage || job.Done != done || job.Total != total {
				t.Errorf("stage counts: %+v, want %s %d/%d", job, stage, done, total)
			}
			if job.Progress < previous || job.Progress < 0 || job.Progress > 1 {
				t.Errorf("progress %g after %g", job.Progress, previous)
			}
			previous = job.Progress
			stages[stage] = true
		})
	})
	close(ready)
	if _, err := handle.Wait(context.Background()); err != nil {
		t.Fatal(err)
	}
	job, _ := s.jobs.Job(handle.ID)
	if job.Progress != 1 || job.State != StateReady {
		t.Fatalf("final job: %+v", job)
	}
	for _, stage := range []Stage{StageScan, StageAnalyze, StageClassify, StageEncode, StageWrite} {
		if !stages[stage] {
			t.Errorf("missing stage %s", stage)
		}
	}
}

func TestBabbleCacheKeyReflectsOtoChanges(t *testing.T) {
	bank, entries := serviceFixture(t, 4)
	source, err := sourceKey(entries)
	if err != nil {
		t.Fatal(err)
	}
	k1 := babbleCacheKey(bank, source)
	otoPath := filepath.Join(bank, "oto.ini")
	data, err := os.ReadFile(otoPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(otoPath, append(data, []byte("\nunit0.wav=extra,0,150,0,50,20\n")...), 0o600); err != nil {
		t.Fatal(err)
	}
	k2 := babbleCacheKey(bank, source)
	if k1 == k2 {
		t.Fatalf("babbleCacheKey did not change after oto.ini edit: %s", k1)
	}
}

var _ index.World = (*serviceWorld)(nil)
