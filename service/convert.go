package service

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/matcher"
	"github.com/yh2237/UtauIDX/speechpool"
	"github.com/yh2237/UtauIDX/vocoder"
	"github.com/yh2237/gograd/dsp"
)

type ConvertRequest struct {
	Index              IndexSpec
	Audio              []float64
	SampleRate         int
	QueryKey           string
	ReferenceF0        []float32
	ReferenceF0FrameMS float64
	CenterHz           float64
	PitchScale         float64
	PitchSemitones     *float64
	PitchCents         func(ms float64) float64
	PitchLeadingMS     float64
	ReplacePitch       bool
	ContinuityBonus    *float64
	Warp               func(channels map[string][]float32, dims map[string]int, analysis *vocoder.ReferenceAnalysis)
	Logf               func(string)
}

type ConvertResult struct {
	Audio       []float64
	SampleRate  int
	F0          []float64
	AutomaticF0 []float64
	Header      index.Header
}

type queryCacheEntry struct {
	key      string
	channels map[string][]float32
	dims     map[string]int
	frames   int
}

func (s *Service) Convert(ctx context.Context, req ConvertRequest) (ConvertResult, error) {
	idx, err := s.EnsureIndex(ctx, req.Index, false, req.Logf)
	if err != nil {
		return ConvertResult{}, err
	}
	if err := ctx.Err(); err != nil {
		return ConvertResult{}, err
	}
	return s.ConvertWithIndex(idx, req)
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

func (s *Service) ConvertWithIndex(idx *index.Index, req ConvertRequest) (ConvertResult, error) {
	if idx == nil || len(req.Audio) == 0 || req.SampleRate <= 0 {
		return ConvertResult{}, errors.New("service: invalid conversion input")
	}
	if req.ContinuityBonus != nil && (!finite(*req.ContinuityBonus) || *req.ContinuityBonus < 0) {
		return ConvertResult{}, errors.New("service: invalid continuity bonus")
	}
	if req.PitchSemitones != nil && !finite(*req.PitchSemitones) {
		return ConvertResult{}, errors.New("service: invalid pitch semitones")
	}
	if !finite(req.CenterHz) || !finite(req.PitchScale) || !finite(req.PitchLeadingMS) {
		return ConvertResult{}, errors.New("service: invalid pitch parameter")
	}
	s.foreground.RLock()
	defer s.foreground.RUnlock()
	channels, dims, frames, err := s.queryFeatures(idx, req)
	if err != nil {
		return ConvertResult{}, err
	}
	needWorldQuery := hasHybridBabbleLanes(idx)
	var analysis vocoder.ReferenceAnalysis
	if needWorldQuery {
		analysis, err = vocoder.AnalyzeReferenceWithResynth(s.cfg.World, req.Audio, req.SampleRate, frames, req.ReferenceF0, req.ReferenceF0FrameMS)
	} else {
		analysis, err = vocoder.AnalyzeReference(s.cfg.World, req.Audio, req.SampleRate, frames, req.ReferenceF0, req.ReferenceF0FrameMS)
	}
	if err != nil {
		return ConvertResult{}, err
	}
	var worldChannels map[string][]float32
	if needWorldQuery && len(analysis.WorldAudio) > 0 {
		worldKey := ""
		if req.QueryKey != "" {
			worldKey = req.QueryKey + "|world"
		}
		wCh, wDims, wFrames, wErr := s.extractQueryFeatures(idx, analysis.WorldAudio, analysis.SampleRate, worldKey)
		if wErr != nil {
			var pending *encoder.NeedInference
			if errors.As(wErr, &pending) {
				return ConvertResult{}, wErr
			}
			// Fall back cleanly to single-domain query if WORLD-domain extraction fails.
		} else if wFrames >= frames {
			for id, vals := range wCh {
				wCh[id] = vals[:frames*wDims[id]]
			}
			worldChannels = wCh
		}
	}
	if req.Warp != nil {
		if worldChannels != nil {
			analysisCopy := analysis
			req.Warp(worldChannels, maps.Clone(dims), &analysisCopy)
		}
		req.Warp(channels, dims, &analysis)
	}
	vocoder.FillVoicedByLevel(analysis.F0, analysis.Levels, -35)
	query := matcher.Query{Frames: analysis.Frames, Channels: channels, WorldChannels: worldChannels, MouthStatic: analysis.MouthStatic, MouthDelta: analysis.MouthDelta, Level5ms: analysis.Levels}
	profile := matcher.ComputeAutoProfile(idx, query)
	config := vocoder.AutoSynthConfig(profile)
	query.Voiced = analysis.Voiced20ms(config.UseSafeRefAP)
	var auto []float64
	if req.PitchSemitones != nil {
		ratio := max(0.5, min(2.0, math.Exp2(*req.PitchSemitones/12)))
		auto = make([]float64, len(analysis.F0))
		for i, hz := range analysis.F0 {
			auto[i] = hz * ratio
		}
	} else {
		auto = vocoder.OutputF0(analysis.F0, idx.F0Median, req.CenterHz, pitchScale(req))
	}
	outF0 := slices.Clone(auto)
	if req.PitchCents != nil {
		center := req.CenterHz
		if center <= 0 {
			center = idx.F0Median
		}
		for row, v := range outF0 {
			if v <= 0 {
				continue
			}
			cents := req.PitchCents(float64(row)*index.WorldFrameMS - req.PitchLeadingMS)
			if !finite(cents) {
				return ConvertResult{}, fmt.Errorf("service: non-finite pitch cents at frame %d", row)
			}
			if req.ReplacePitch {
				v = center
			}
			outF0[row] = v * math.Exp2(cents/1200)
		}
	}
	matched, err := matcher.Match(idx, query, matcher.Options{Profile: &profile, ContinuityBonus: req.ContinuityBonus})
	if err != nil {
		return ConvertResult{}, err
	}
	audio, err := (&vocoder.WorldVocoder{World: s.cfg.World}).Synthesize(idx, matched, vocoder.SynthRequest{ReferenceF0: analysis.F0, OutputF0: outF0, ReferenceLevel: analysis.Levels, ReferenceAP: analysis.SafeRefAP, Config: &config})
	if err != nil {
		return ConvertResult{}, err
	}
	return ConvertResult{Audio: audio, SampleRate: idx.SampleRate, F0: outF0, AutomaticF0: auto, Header: idx.Header}, nil
}

func pitchScale(req ConvertRequest) float64 {
	if req.PitchScale == 0 {
		return 1
	}
	return req.PitchScale
}

func hasHybridBabbleLanes(idx *index.Index) bool {
	if idx == nil {
		return false
	}
	hasWorld, hasOLA := false, false
	for _, f := range idx.Files {
		switch f.Layer {
		case speechpool.LayerBabble:
			hasWorld = true
		case speechpool.LayerOLABabble:
			hasOLA = true
		}
		if hasWorld && hasOLA {
			return true
		}
	}
	return false
}

func (s *Service) queryFeatures(idx *index.Index, req ConvertRequest) (map[string][]float32, map[string]int, int, error) {
	return s.extractQueryFeatures(idx, req.Audio, req.SampleRate, req.QueryKey)
}

func (s *Service) extractQueryFeatures(idx *index.Index, audio []float64, sampleRate int, key string) (map[string][]float32, map[string]int, int, error) {
	if key != "" {
		s.queryMu.Lock()
		for i, cached := range s.queries {
			if cached.key == key && queryCompatible(cached, idx) {
				s.queries = append(append(s.queries[:i:i], s.queries[i+1:]...), cached)
				s.queryMu.Unlock()
				return cloneChannels(cached.channels), maps.Clone(cached.dims), cached.frames, nil
			}
		}
		s.queryMu.Unlock()
	}
	wav := make([]float32, len(audio))
	for i, sample := range audio {
		wav[i] = float32(sample)
	}
	if sampleRate != encoder.SampleRate {
		wav = dsp.Resample(wav, sampleRate, encoder.SampleRate)
	}
	channels := make(map[string][]float32)
	dims := make(map[string]int)
	frames := math.MaxInt
	var need encoder.NeedInference
	for _, meta := range idx.Header.Channels {
		model := s.cfg.Encoders.Get(meta.ID)
		if model == nil || model.Dims() != meta.Dims {
			return nil, nil, 0, fmt.Errorf("service: missing compatible encoder %q", meta.ID)
		}
		values, n, err := model.Extract(wav)
		if err != nil {
			var pending *encoder.NeedInference
			if errors.As(err, &pending) {
				need.Jobs = append(need.Jobs, pending.Jobs...)
				continue
			}
			return nil, nil, 0, err
		}
		if n <= 0 || len(values) != n*meta.Dims {
			return nil, nil, 0, fmt.Errorf("service: invalid query features for %q", meta.ID)
		}
		channels[meta.ID], dims[meta.ID] = values, meta.Dims
		frames = min(frames, n)
	}
	if len(need.Jobs) > 0 {
		return nil, nil, 0, &need
	}
	if frames == math.MaxInt {
		return nil, nil, 0, errors.New("service: no query features")
	}
	for id, values := range channels {
		channels[id] = values[:frames*dims[id]]
	}
	if key != "" {
		s.queryMu.Lock()
		s.queries = append(s.queries, queryCacheEntry{key: key, channels: cloneChannels(channels), dims: maps.Clone(dims), frames: frames})
		if len(s.queries) > 8 {
			s.queries = s.queries[1:]
		}
		s.queryMu.Unlock()
	}
	return channels, dims, frames, nil
}

func queryCompatible(c queryCacheEntry, idx *index.Index) bool {
	if len(c.dims) != len(idx.Header.Channels) {
		return false
	}
	for _, meta := range idx.Header.Channels {
		if c.dims[meta.ID] != meta.Dims {
			return false
		}
	}
	return true
}

func cloneChannels(src map[string][]float32) map[string][]float32 {
	dst := make(map[string][]float32, len(src))
	for id, values := range src {
		dst[id] = slices.Clone(values)
	}
	return dst
}
