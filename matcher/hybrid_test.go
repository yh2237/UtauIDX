package matcher

import (
	"testing"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/internal/worldcodec"
	"github.com/yh2237/UtauIDX/speechpool"
)

func TestMatchHybridWorldChannelsUsesDomainQueryForWorldLane(t *testing.T) {
	const (
		dims    = 4
		apBands = 5
		frames  = 4
	)
	// Frames 0,1 = LayerBabble (WORLD lane), Frames 2,3 = LayerOLABabble (OLA lane).
	// WORLD lane keys point along [0,1,0,0] and [0,0,1,0].
	// OLA lane keys point along [1,0,0,0] and [0,0,0,1].
	chVals := []float32{
		0, 1, 0, 0, // frame 0 (WORLD)
		0, 0, 1, 0, // frame 1 (WORLD)
		1, 0, 0, 0, // frame 2 (OLA)
		0, 0, 0, 1, // frame 3 (OLA)
	}
	idx := &index.Index{
		Header: index.Header{
			Version:    index.Version,
			SampleRate: 44100,
			FFTSize:    2048,
			APBands:    apBands,
			Frames:     frames,
			F0Median:   220,
			Files: []index.FileEntry{
				{Path: "world.wav", Layer: speechpool.LayerBabble},
				{Path: "ola.wav", Layer: speechpool.LayerOLABabble},
			},
			Channels: []index.ChannelMeta{{ID: encoder.IDWavLMBasePlusL6, Dims: dims}},
		},
		Channels:      map[string][]float32{encoder.IDWavLMBasePlusL6: chVals},
		Spectrum:      make([]float32, frames*worldcodec.SubFrames*worldcodec.SpectrumDims),
		Aperiodicity:  make([]float32, frames*worldcodec.SubFrames*apBands),
		F0:            make([]float32, frames*worldcodec.SubFrames),
		FileID:        []int32{0, 0, 1, 1},
		Position:      []int32{0, 1, 0, 1},
		GlitchPenalty: make([]float32, frames),
	}
	for i := range idx.F0 {
		idx.F0[i] = 220
	}
	idx.EnsureDerived()

	// Query frame 0: raw query matches OLA frame 2 weakly (0.6), world query matches WORLD frame 0 strongly (1.0)
	// Query frame 1: raw query matches OLA frame 3 strongly (1.0), world query matches WORLD frame 1 weakly (0.5)
	zero := 0.0
	res, err := Match(idx, Query{
		Frames: 2,
		Channels: map[string][]float32{
			encoder.IDWavLMBasePlusL6: {
				0.6, 0, 0, 0.8,
				0, 0, 0, 1.0,
			},
		},
		WorldChannels: map[string][]float32{
			encoder.IDWavLMBasePlusL6: {
				0, 1.0, 0, 0,
				0, 0.8, 0.6, 0,
			},
		},
	}, Options{
		ChannelWeights:  map[string]float64{encoder.IDWavLMBasePlusL6: 1},
		ContinuityBonus: &zero,
		ContextWeight:   &zero,
		GlitchScale:     &zero,
	})
	if err != nil {
		t.Fatalf("Match failed: %v", err)
	}
	if res.Nearest[0][0] != 0 {
		t.Fatalf("frame 0 matched %d, want 0 (WORLD lane via WorldChannels)", res.Nearest[0][0])
	}
	if res.Nearest[1][0] != 3 {
		t.Fatalf("frame 1 matched %d, want 3 (OLA lane via Channels)", res.Nearest[1][0])
	}
}

func TestComputeAutoProfileHybridUsesWorldQuery(t *testing.T) {
	const dims, apBands, frames = 4, 5, 4
	chVals := []float32{
		0, 1, 0, 0, // frame 0 (WORLD)
		0, 1, 0, 0, // frame 1 (WORLD)
		1, 0, 0, 0, // frame 2 (OLA)
		1, 0, 0, 0, // frame 3 (OLA)
	}
	idx := &index.Index{
		Header: index.Header{
			Version: index.Version, SampleRate: 44100, FFTSize: 2048, APBands: apBands,
			Frames: frames, F0Median: 220,
			Files: []index.FileEntry{
				{Path: "world.wav", Layer: speechpool.LayerBabble},
				{Path: "ola.wav", Layer: speechpool.LayerOLABabble},
			},
			Channels: []index.ChannelMeta{{ID: encoder.IDWavLMBasePlusL6, Dims: dims}},
		},
		Channels:      map[string][]float32{encoder.IDWavLMBasePlusL6: chVals},
		Spectrum:      make([]float32, frames*worldcodec.SubFrames*worldcodec.SpectrumDims),
		Aperiodicity:  make([]float32, frames*worldcodec.SubFrames*apBands),
		F0:            make([]float32, frames*worldcodec.SubFrames),
		FileID:        []int32{0, 0, 1, 1},
		Position:      []int32{0, 1, 0, 1},
		GlitchPenalty: make([]float32, frames),
	}
	idx.EnsureDerived()
	// Raw query is orthogonal to OLA (cos=0) and WORLD (cos=0), while WorldChannels matches WORLD perfectly (cos=1).
	q := Query{
		Frames:        2,
		Channels:      map[string][]float32{encoder.IDWavLMBasePlusL6: {0, 0, 1, 0, 0, 0, 1, 0}},
		WorldChannels: map[string][]float32{encoder.IDWavLMBasePlusL6: {0, 1, 0, 0, 0, 1, 0, 0}},
	}
	prof := ComputeAutoProfile(idx, q)
	if prof.Cos1W6 < 0.99 {
		t.Fatalf("hybrid ComputeAutoProfile Cos1W6 = %.4f, want ~1.0 from WorldChannels on LayerBabble", prof.Cos1W6)
	}
}

func TestMatchContextFramesChecksPositionContinuity(t *testing.T) {
	const dims, apBands, frames = 4, 5, 4
	// Same FileID=0: (j=0, j=1) have non-contiguous Positions (0, 10) across a quiet-trimmed gap;
	// (j=2, j=3) have contiguous Positions (20, 21).
	// At t=0: j=0 sim=0.85, j=2 sim=0.80. At t=1: both j=1 and j=3 have sim=1.0.
	// With ContextWeight=1.0, j=2 must be boosted by contiguous j=3 ((0.80+1.0)/2 = 0.90),
	// whereas j=0 must NOT be boosted by non-contiguous j=1 (stays 0.85).
	chVals := []float32{
		0.85, 0, 0.52678, 0, // j=0, pos=0
		0, 1, 0, 0, // j=1, pos=10 (non-contiguous!)
		0.80, 0, 0.60, 0, // j=2, pos=20
		0, 1, 0, 0, // j=3, pos=21 (contiguous with j=2!)
	}
	idx := &index.Index{
		Header: index.Header{
			Version: index.Version, SampleRate: 44100, FFTSize: 2048, APBands: apBands,
			Frames: frames, F0Median: 220,
			Files:    []index.FileEntry{{Path: "a.wav", Layer: speechpool.LayerRaw}},
			Channels: []index.ChannelMeta{{ID: encoder.IDWavLMBasePlusL6, Dims: dims}},
		},
		Channels:      map[string][]float32{encoder.IDWavLMBasePlusL6: chVals},
		Spectrum:      make([]float32, frames*worldcodec.SubFrames*worldcodec.SpectrumDims),
		Aperiodicity:  make([]float32, frames*worldcodec.SubFrames*apBands),
		F0:            make([]float32, frames*worldcodec.SubFrames),
		FileID:        []int32{0, 0, 0, 0},
		Position:      []int32{0, 10, 20, 21},
		GlitchPenalty: make([]float32, frames),
	}
	for i := range idx.F0 {
		idx.F0[i] = 220
	}
	idx.EnsureDerived()
	zero, cw := 0.0, 1.0
	res, err := Match(idx, Query{
		Frames: 2,
		Channels: map[string][]float32{
			encoder.IDWavLMBasePlusL6: {
				1, 0, 0, 0,
				0, 1, 0, 0,
			},
		},
	}, Options{
		ChannelWeights:  map[string]float64{encoder.IDWavLMBasePlusL6: 1},
		ContinuityBonus: &zero,
		ContextWeight:   &cw,
		GlitchScale:     &zero,
	})
	if err != nil {
		t.Fatalf("Match failed: %v", err)
	}
	if res.Nearest[0][0] != 2 {
		t.Fatalf("frame 0 matched %d (scores %v), want 2 (contiguous neighbor j=3 should boost j=2, non-contiguous j=1 must not boost j=0)", res.Nearest[0][0], res.Scores[0])
	}
}
