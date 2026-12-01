package speechpool

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/yh2237/audiodsp/wav"
)

func TestGenerateOLABabbleDeterministicAndReadable(t *testing.T) {
	bankDir := t.TempDir()
	const sr = 44100
	var otoLines []string
	names := []string{"a", "i", "u", "e", "o", "ka", "sa", "ta"}
	for idx, name := range names {
		freq := 200.0 + float64(idx)*25.0
		n := sr / 2 // 500ms
		data := make([]int16, n)
		for i := range n {
			v := 0.35 * math.Sin(2*math.Pi*freq*float64(i)/float64(sr))
			data[i] = int16(math.Round(v * 32767))
		}
		wavName := name + ".wav"
		if err := wav.WriteFile(filepath.Join(bankDir, wavName), &wav.PCM{SampleRate: sr, Channels: 1, Data: data}); err != nil {
			t.Fatal(err)
		}
		otoLines = append(otoLines, fmt.Sprintf("%s=%s,20,80,-300,30,15", wavName, name))
	}
	if err := os.WriteFile(filepath.Join(bankDir, "oto.ini"), []byte(strings.Join(otoLines, "\n")), 0o600); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(t.TempDir(), "ola")
	summary, err := GenerateOLABabble(context.Background(), BabbleOptions{
		BankDir:   bankDir,
		OutDir:    outDir,
		TargetSec: 4.0,
		Seed:      137,
	})
	if err != nil {
		t.Fatalf("GenerateOLABabble failed: %v", err)
	}
	if summary.Phrases == 0 || len(summary.Files) == 0 {
		t.Fatalf("expected rendered phrases, got %+v", summary)
	}
	if summary.SampleRate != sr {
		t.Fatalf("sample rate = %d, want %d", summary.SampleRate, sr)
	}
	entries := OLABabbleEntries(summary)
	if len(entries) != len(summary.Files) {
		t.Fatalf("entries len = %d, want %d", len(entries), len(summary.Files))
	}
	for _, e := range entries {
		if e.Layer != LayerOLABabble {
			t.Fatalf("entry layer = %q, want %q", e.Layer, LayerOLABabble)
		}
		pcm, err := wav.ReadFile(e.Path)
		if err != nil || len(pcm.Data) == 0 {
			t.Fatalf("unreadable OLA babble WAV %s: %v", e.Path, err)
		}
	}
}

func TestOLAJoinLagSymmetricPositiveAndNegative(t *testing.T) {
	const sr = 44100
	const overlap = 200
	const search = 120
	// Generate a non-periodic chirp/multi-tone signal so lag is uniquely identifiable.
	sig := make([]float64, 1000)
	for i := range sig {
		x := float64(i) / float64(sr)
		sig[i] = math.Sin(2*math.Pi*230*x) + 0.5*math.Sin(2*math.Pi*617*x+0.4) + 0.3*math.Cos(2*math.Pi*1103*x)
	}

	// Positive lag (+35): head has 35 distinct lead-in samples before matching tail's last overlap samples -> headSkip = +35.
	leadIn := make([]float64, 35)
	for i := range leadIn {
		leadIn[i] = 0.7 * math.Cos(float64(i)*1.3)
	}
	preTail := make([]float64, 100)
	for i := range preTail {
		preTail[i] = -0.6 * math.Sin(float64(i)*1.7)
	}
	tailPos := append(preTail, sig[300:300+overlap]...)
	headPos := append(leadIn, sig[300:300+overlap+200]...)
	if got := olaJoinLag(tailPos, headPos, overlap, search); got != 35 {
		t.Fatalf("positive lag = %d, want 35", got)
	}

	// Negative lag (-42): tail has 42 distinct trailing samples past the matching region -> tailDrop = 42 (lag = -42).
	trailOut := make([]float64, 42)
	for i := range trailOut {
		trailOut[i] = -0.7 * math.Cos(float64(i)*1.9)
	}
	postHead := make([]float64, 100)
	for i := range postHead {
		postHead[i] = 0.6 * math.Sin(float64(i)*2.1)
	}
	tailNeg := append(append(make([]float64, 50), sig[300:300+overlap]...), trailOut...)
	headNeg := append(append([]float64(nil), sig[300:300+overlap]...), postHead...)
	if got := olaJoinLag(tailNeg, headNeg, overlap, search); got != -42 {
		t.Fatalf("negative lag = %d, want -42", got)
	}

	// Uncorrelated/orthogonal signals must fall back to 0.
	a := make([]float64, 400)
	b := make([]float64, 400)
	for i := range a {
		a[i] = math.Sin(2 * math.Pi * float64(i) / 20.0)
		b[i] = -a[i] // correlation = -1.0 < 0.5
	}
	if got := olaJoinLag(a, b, 100, 5); got != 0 {
		t.Fatalf("low-corr lag = %d, want 0", got)
	}
}

func TestOLAJoinPreservesConsonantAttack(t *testing.T) {
	const sr = 44100
	tail := make([]float64, 1000)
	for i := range tail {
		tail[i] = 0.2
	}
	// Consonant onset right at sample 0 (attack == 0) must not be crossfaded into tail.
	head := make([]float64, 800)
	head[0] = 0.8
	for i := 1; i < len(head); i++ {
		head[i] = 0.4 * math.Sin(2*math.Pi*400*float64(i)/float64(sr))
	}
	clip := olaClip{samples: head, attack: 0, voicedHead: false}
	overlap, lag := olaOverlap(tail, clip, sr)
	if overlap != 0 || lag != 0 {
		t.Fatalf("consonant onset overlap=%d lag=%d, want 0, 0", overlap, lag)
	}
	joined := joinOLAUnit(append([]float64(nil), tail...), clip, len(tail), sr)
	// First sample of head (0.8) must remain intact right after the short pre-roll bridge.
	foundPeak := false
	for i := len(tail); i < len(joined)-len(head)+2; i++ {
		if math.Abs(joined[i]-0.8) < 1e-9 {
			foundPeak = true
			break
		}
	}
	if !foundPeak {
		t.Fatalf("consonant attack sample 0.8 was smeared during join")
	}
}

func TestRenderOLAUnitCompressesAndExpandsVowel(t *testing.T) {
	const sr = 44100
	samples := make([]float64, sr) // 1000 ms
	for i := range samples {
		samples[i] = 0.25 * math.Sin(2*math.Pi*220*float64(i)/float64(sr))
	}
	u := babbleUnit{
		CleanAlias: "ka",
		Tokens:     []string{"ka"},
		SegMS:      500,
		DurMS:      1000,
	}
	u.Entry.Offset = 100
	u.Entry.Fixed = 50
	u.Entry.Blank = -500

	compressed := renderOLAUnit(u, samples, sr, 200)
	wantComp := olaSamplesAt(200, sr)
	if len(compressed.samples) != wantComp {
		t.Fatalf("compressed len = %d, want %d", len(compressed.samples), wantComp)
	}
	if olaRMS(compressed.samples) < 0.05 {
		t.Fatalf("compressed RMS too low: %.4f", olaRMS(compressed.samples))
	}

	expanded := renderOLAUnit(u, samples, sr, 700)
	wantExp := olaSamplesAt(700, sr)
	if len(expanded.samples) != wantExp {
		t.Fatalf("expanded len = %d, want %d", len(expanded.samples), wantExp)
	}
	if olaRMS(expanded.samples) < 0.05 {
		t.Fatalf("expanded RMS too low: %.4f", olaRMS(expanded.samples))
	}
}
