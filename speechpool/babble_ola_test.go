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
