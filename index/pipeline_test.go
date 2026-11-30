package index

import (
	"context"
	"fmt"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/speechpool"
)

func TestEstimateC35SamplesForwardFiles(t *testing.T) {
	dir := t.TempDir()
	entries := make([]speechpool.Entry, 40)
	for i := range entries {
		entries[i] = speechpool.Entry{Path: testWAV(t, dir, fmt.Sprintf("sample%02d.wav", i), 16000, 160, int16(1000+i))}
	}
	world := &testWorld{}
	cache := OpenPartCache(filepath.Join(dir, "parts"))
	var lastDone, lastTotal int
	c35, _, err := EstimateC35(context.Background(), entries, world, cache, 16000, func(done, total int) {
		if done <= lastDone {
			t.Errorf("progress regressed: %d after %d", done, lastDone)
		}
		lastDone, lastTotal = done, total
	})
	if err != nil {
		t.Fatal(err)
	}
	if c35 >= 1.10 && c35 <= 1.40 {
		t.Fatalf("fixture C35 %g is borderline", c35)
	}
	if got := world.calls.Load(); got != 32 {
		t.Fatalf("WORLD calls = %d, want 32", got)
	}
	if lastDone != 32 || lastTotal != 40 {
		t.Fatalf("progress = %d/%d", lastDone, lastTotal)
	}
	if _, _, err := EstimateC35(context.Background(), entries, world, cache, 16000, nil); err != nil {
		t.Fatal(err)
	}
	if got := world.calls.Load(); got != 32 {
		t.Fatalf("sample cache was not reused: %d", got)
	}
}

func TestEstimateC35FallsBackAfterUnusableSample(t *testing.T) {
	dir := t.TempDir()
	entries := make([]speechpool.Entry, 33)
	for i := range entries {
		entries[i] = speechpool.Entry{Path: filepath.Join(dir, fmt.Sprintf("missing%02d.wav", i))}
	}
	// For 33 entries, the 32 evenly spaced sample indices skip index 31.
	entries[31].Path = testWAV(t, dir, "usable.wav", 16000, 160, 1000)
	world := &testWorld{}
	var completed int
	c35, rate, err := EstimateC35(context.Background(), entries, world, nil, 16000, func(done, total int) {
		if total != len(entries) {
			t.Errorf("progress total = %d", total)
		}
		completed = done
	})
	if err != nil || c35 <= 0 || rate != 16000 {
		t.Fatalf("C35=%g, rate=%d, err=%v", c35, rate, err)
	}
	if completed != len(entries) || world.calls.Load() != 1 {
		t.Fatalf("progress=%d, WORLD calls=%d", completed, world.calls.Load())
	}
}

func TestBuildPipelineMatchesSequentialParts(t *testing.T) {
	dir := t.TempDir()
	entries := []speechpool.Entry{
		{Path: testWAV(t, dir, "a.wav", 16000, 160, 1000), Layer: speechpool.LayerRaw},
		{Path: filepath.Join(dir, "missing.wav"), Layer: speechpool.LayerRaw},
		{Path: testWAV(t, dir, "b.wav", 22050, 160, 2000), Layer: speechpool.LayerBabble, Reversed: true},
	}
	models := []buildEncoder{}
	for _, enc := range []encoder.Encoder{&testEncoder{id: "a", dims: 4, frames: 8}, &testEncoder{id: "b", dims: 3, frames: 8}} {
		model, err := describeEncoder(enc)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, model)
	}
	var stages []string
	got, err := buildPipeline(context.Background(), entries, &testWorld{}, models, BuildOptions{StageProgress: func(stage string, _, _ int) { stages = append(stages, stage) }}, 16000)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]buildPart, len(entries))
	for i, entry := range entries {
		part, err := analyzeRecording(entry, &testWorld{}, nil, 16000)
		if err != nil {
			t.Fatal(err)
		}
		if part.Usable {
			want[i], err = encodeRecording(entry, part, models, nil)
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatal("pipeline parts differ from sequential analysis and encoding")
	}
	if len(stages) != 2*len(entries) {
		t.Fatalf("stage callbacks = %d", len(stages))
	}
	if stages[len(stages)-1] != "encode" {
		t.Fatalf("final stage = %s", stages[len(stages)-1])
	}
}
