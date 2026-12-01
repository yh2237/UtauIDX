package index

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/internal/worldcodec"
	"github.com/yh2237/UtauIDX/speechpool"
	"github.com/yh2237/audiodsp/wav"
)

type BuildOptions struct {
	TargetSampleRate      int
	Source, CacheKey      string
	Color, Tone, PoolMode string
	Reversed              bool
	Cache                 *PartCache
	Progress              func(done, total int)
	StageProgress         func(stage string, done, total int)
}

func RecordingSpan(regions []speechpool.Region, durMS float64) (start, end float64) {
	start, end = math.Inf(1), math.Inf(-1)
	for _, region := range regions {
		last := durMS - region.Blank
		if region.Blank < 0 {
			last = region.Offset - region.Blank
		}
		if last > region.Offset {
			start, end = min(start, region.Offset), max(end, last)
		}
	}
	if start >= end {
		return 0, durMS
	}
	return max(start, 0), min(end, durMS)
}

type buildEncoder struct {
	encoder.Encoder
	meta ChannelMeta
}

func describeEncoder(enc encoder.Encoder) (buildEncoder, error) {
	if enc == nil {
		return buildEncoder{}, errors.New("index: nil encoder")
	}
	meta := ChannelMeta{ID: enc.ID(), Dims: enc.Dims()}
	if meta.ID == "" || meta.Dims <= 0 || meta.Dims > maxDims {
		return buildEncoder{}, fmt.Errorf("index: invalid encoder %q with %d dimensions", meta.ID, meta.Dims)
	}
	return buildEncoder{Encoder: enc, meta: meta}, nil
}

type buildPart struct {
	WorldPart
	channels [][]float32
}

func Build(entries []speechpool.Entry, world World, encoders []encoder.Encoder, opts BuildOptions) (*Index, error) {
	return BuildContext(context.Background(), entries, world, encoders, opts)
}

func BuildContext(ctx context.Context, entries []speechpool.Entry, world World, encoders []encoder.Encoder, opts BuildOptions) (*Index, error) {
	started := time.Now()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if world == nil {
		return nil, errors.New("index: nil WORLD analyzer")
	}
	if len(encoders) == 0 {
		return nil, errors.New("index: at least one encoder is required")
	}
	idx := &Index{
		Header: Header{Version: Version, Source: opts.Source, CacheKey: opts.CacheKey,
			Color: opts.Color, Tone: opts.Tone, PoolMode: opts.PoolMode, Reversed: opts.Reversed,
			CreatedAtUnix: started.Unix()},
		Channels: make(map[string][]float32, len(encoders)),
	}
	models := make([]buildEncoder, 0, len(encoders))
	seen := make(map[string]bool, len(encoders))
	for _, enc := range encoders {
		model, err := describeEncoder(enc)
		if err != nil {
			return nil, err
		}
		if seen[model.meta.ID] {
			return nil, fmt.Errorf("index: duplicate encoder %q", model.meta.ID)
		}
		seen[model.meta.ID] = true
		models = append(models, model)
		idx.Header.Channels = append(idx.Header.Channels, model.meta)
	}
	rate := opts.TargetSampleRate
	if rate <= 0 {
		rate = chooseIndexRate(entries)
	}
	if rate <= 0 || rate > maxRate {
		return nil, fmt.Errorf("index: no usable target sample rate (%d)", rate)
	}
	idx.SampleRate = rate

	results, err := buildPipeline(ctx, entries, world, models, opts, rate)
	if err != nil {
		return nil, err
	}
	var estimatedFrames int
	for _, part := range results {
		if part.Usable {
			if part.UsableFrames > maxFrames-estimatedFrames {
				return nil, errors.New("index: too many frames")
			}
			estimatedFrames += part.UsableFrames
		}
	}
	if estimatedFrames > 0 {
		for _, part := range results {
			if part.Usable {
				if n, ok := arrayLength(estimatedFrames, SubFrames*SpectrumDims, 4); ok {
					idx.Spectrum = make([]float32, 0, n)
				}
				if part.APBands > 0 && part.APBands <= maxAPBands {
					if n, ok := arrayLength(estimatedFrames, SubFrames*part.APBands, 4); ok {
						idx.Aperiodicity = make([]float32, 0, n)
					}
				}
				break
			}
		}
		if n, ok := arrayLength(estimatedFrames, SubFrames, 4); ok {
			idx.F0 = make([]float32, 0, n)
		}
		idx.FileID = make([]int32, 0, estimatedFrames)
		idx.Position = make([]int32, 0, estimatedFrames)
		for _, meta := range idx.Header.Channels {
			if n, ok := arrayLength(estimatedFrames, meta.Dims, 4); ok {
				idx.Channels[meta.ID] = make([]float32, 0, n)
			}
		}
	}
	for i, part := range results {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !part.Usable {
			continue
		}
		if idx.FFTSize == 0 {
			idx.FFTSize, idx.APBands = part.FFTSize, part.APBands
		}
		if idx.FFTSize != part.FFTSize || idx.APBands != part.APBands {
			return nil, fmt.Errorf("index: incompatible WORLD shape in %s", entries[i].Path)
		}
		if part.UsableFrames > maxFrames-idx.Frames {
			return nil, errors.New("index: too many frames")
		}
		entry := entries[i]
		fid := int32(len(idx.Files))
		idx.Files = append(idx.Files, FileEntry{Path: entry.Path, Layer: entry.Layer, Penalty: entry.Penalty, Reversed: entry.Reversed})
		idx.Frames += part.UsableFrames
		idx.Spectrum = append(idx.Spectrum, part.Spectrum...)
		idx.Aperiodicity = append(idx.Aperiodicity, part.Aperiodicity...)
		idx.F0 = append(idx.F0, part.F0...)
		idx.Position = append(idx.Position, part.Position...)
		for range part.UsableFrames {
			idx.FileID = append(idx.FileID, fid)
		}
		for c, meta := range idx.Header.Channels {
			idx.Channels[meta.ID] = append(idx.Channels[meta.ID], part.channels[c]...)
		}
		results[i] = buildPart{}
	}
	if idx.Frames == 0 {
		return nil, errors.New("index: no usable frames in the recordings")
	}
	if err := idx.Header.validateShape(); err != nil {
		return nil, err
	}
	for _, meta := range idx.Header.Channels {
		idx.Channels[meta.ID] = normalizedChannel(idx.Channels[meta.ID], idx.Frames, meta.Dims)
	}
	worldcodec.RoundToHalfInPlace(idx.Spectrum)
	worldcodec.RoundToHalfInPlace(idx.Aperiodicity)
	worldcodec.RoundToHalfInPlace(idx.F0)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	idx.computeStatistics()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	idx.BuildDurationMS = time.Since(started).Milliseconds()
	return idx, nil
}

type analyzedRecording struct {
	i     int
	part  WorldPart
	audio *recordingAudio
}

func buildPipeline(ctx context.Context, entries []speechpool.Entry, world World, models []buildEncoder, opts BuildOptions, rate int) ([]buildPart, error) {
	total := len(entries)
	results := make([]buildPart, total)
	errs := make([]error, total)
	workers := min(runtime.GOMAXPROCS(0), total)
	encodeWorkers := 1
	if workers > 1 {
		parallel := true
		for _, model := range models {
			capability, ok := model.Encoder.(interface{ ParallelCPU() bool })
			if !ok || !capability.ParallelCPU() {
				parallel = false
				break
			}
		}
		if parallel && !encoder.AcceleratorAvailable() {
			encodeWorkers = min(2, workers)
		}
	}
	queue := make(chan analyzedRecording, min(8, max(2, workers)))
	workCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var next atomic.Int64
	var progressMu sync.Mutex
	analyzeDone, encodeDone := 0, 0
	var producers sync.WaitGroup
	for range workers {
		producers.Go(func() {
			for {
				i := int(next.Add(1)) - 1
				if i >= total || workCtx.Err() != nil {
					return
				}
				entry := entries[i]
				audio, readErr := readRecording(entry.Path, entry.Reversed)
				var part WorldPart
				if readErr == nil {
					durMS := float64(len(audio.samples)) * 1000 / float64(audio.rate)
					start, end := RecordingSpan(entry.Regions, durMS)
					if entry.Reversed {
						start, end = max(0, durMS-end), min(durMS, durMS-start)
					}
					var err error
					part, err = loadOrAnalyzeWorld(world, audio, opts.Cache, rate, start, end)
					if err != nil {
						errs[i] = fmt.Errorf("%s: %w", entry.Path, err)
						cancel()
						return
					}
					if part.Usable && channelsNeedExtraction(audio, models, opts.Cache) {
						audio.wav16k = audio.resample(encoder.SampleRate)
					}
				}
				progressMu.Lock()
				analyzeDone++
				if opts.StageProgress != nil {
					opts.StageProgress("analyze", analyzeDone, total)
				}
				progressMu.Unlock()
				select {
				case queue <- analyzedRecording{i, part, audio}:
				case <-workCtx.Done():
					return
				}
			}
		})
	}
	go func() { producers.Wait(); close(queue) }()
	var consumers sync.WaitGroup
	for range encodeWorkers {
		consumers.Go(func() {
			for item := range queue {
				if workCtx.Err() != nil {
					continue
				}
				if item.part.Usable {
					results[item.i], errs[item.i] = encodeRecordingWithAudio(entries[item.i], item.part, item.audio, models, opts.Cache)
					if errs[item.i] != nil {
						errs[item.i] = fmt.Errorf("%s: %w", entries[item.i].Path, errs[item.i])
						var need *encoder.NeedInference
						if !errors.As(errs[item.i], &need) {
							cancel()
						}
					}
				}
				item.audio = nil
				progressMu.Lock()
				encodeDone++
				if opts.StageProgress != nil {
					opts.StageProgress("encode", encodeDone, total)
				}
				if opts.Progress != nil {
					opts.Progress(encodeDone, total)
				}
				progressMu.Unlock()
			}
		})
	}
	consumers.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var jobs inferenceBatch
	for _, err := range errs {
		if err != nil && !jobs.capture(err) {
			return nil, err
		}
	}
	if jobs.pending {
		return nil, &jobs.need
	}
	return results, nil
}

func channelsNeedExtraction(audio *recordingAudio, models []buildEncoder, cache *PartCache) bool {
	if cache == nil {
		return true
	}
	for _, model := range models {
		key := channelKey(audio.data, model.meta.ID, audio.reversed)
		if _, ok := cache.loadChannel(key, model.meta.Dims); !ok {
			return true
		}
	}
	return false
}

// EstimateC35 analyzes forward recordings and warms their WORLD cache entries.
func EstimateC35(ctx context.Context, entries []speechpool.Entry, world World, cache *PartCache, targetRate int, progress func(done, total int)) (c35 float64, rate int, err error) {
	if err = ctx.Err(); err != nil {
		return 0, 0, err
	}
	if world == nil {
		return 0, 0, errors.New("index: nil WORLD analyzer")
	}
	forward := make([]speechpool.Entry, 0, len(entries))
	for _, entry := range entries {
		if !entry.Reversed {
			forward = append(forward, entry)
		}
	}
	if len(forward) == 0 {
		forward = entries
	}
	rate = targetRate
	if rate <= 0 {
		rate = chooseIndexRate(forward)
	}
	if rate <= 0 || rate > maxRate {
		return 0, rate, fmt.Errorf("index: no usable target sample rate (%d)", rate)
	}
	selected := make([]int, len(forward))
	for i := range selected {
		selected[i] = i
	}
	if len(forward) > 32 {
		selected = make([]int, 32)
		for i := range selected {
			selected[i] = i * (len(forward) - 1) / 31
		}
	}
	analyze := func(indices []int, offset int) ([]WorldPart, error) {
		return processFilesContext(ctx, len(indices), func(done, _ int) {
			if progress != nil {
				progress(offset+done, len(forward))
			}
		}, func(i int) (WorldPart, error) {
			part, analyzeErr := analyzeRecording(forward[indices[i]], world, cache, rate)
			if analyzeErr != nil {
				analyzeErr = fmt.Errorf("%s: %w", forward[indices[i]].Path, analyzeErr)
			}
			return part, analyzeErr
		})
	}
	parts, err := analyze(selected, 0)
	if err != nil {
		return 0, rate, err
	}
	sampleC35, err := c35FromParts(ctx, parts)
	if err != nil && (len(forward) <= 32 || ctx.Err() != nil) {
		return 0, rate, err
	}
	if err == nil && (len(forward) <= 32 || sampleC35 < 1.10 || sampleC35 > 1.40) {
		return sampleC35, rate, nil
	}
	all := make([]WorldPart, len(forward))
	chosen := make([]bool, len(forward))
	for i, fileIndex := range selected {
		all[fileIndex], chosen[fileIndex] = parts[i], true
	}
	remaining := make([]int, 0, len(forward)-32)
	for i := range forward {
		if !chosen[i] {
			remaining = append(remaining, i)
		}
	}
	rest, err := analyze(remaining, 32)
	if err != nil {
		return 0, rate, err
	}
	for i, fileIndex := range remaining {
		all[fileIndex] = rest[i]
	}
	c35, err = c35FromParts(ctx, all)
	return c35, rate, err
}

func c35FromParts(ctx context.Context, parts []WorldPart) (float64, error) {
	var spectrum, f0 []float32
	for _, part := range parts {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		if part.Usable {
			spectrum = append(spectrum, part.Spectrum...)
			f0 = append(f0, part.F0...)
		}
	}
	if len(spectrum) == 0 {
		return 0, errors.New("index: no usable frames in the recordings")
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	return c35ForWorldData(spectrum, f0, nil), nil
}

func analyzeRecording(entry speechpool.Entry, world World, cache *PartCache, rate int) (WorldPart, error) {
	audio, err := readRecording(entry.Path, entry.Reversed)
	if err != nil {
		return WorldPart{}, nil
	}
	durMS := float64(len(audio.samples)) * 1000 / float64(audio.rate)
	start, end := RecordingSpan(entry.Regions, durMS)
	if entry.Reversed {
		start, end = max(0, durMS-end), min(durMS, durMS-start)
	}
	return loadOrAnalyzeWorld(world, audio, cache, rate, start, end)
}

func encodeRecording(entry speechpool.Entry, part WorldPart, models []buildEncoder, cache *PartCache) (buildPart, error) {
	audio, err := readRecording(entry.Path, entry.Reversed)
	if err != nil {
		return buildPart{}, err
	}
	return encodeRecordingWithAudio(entry, part, audio, models, cache)
}

func encodeRecordingWithAudio(entry speechpool.Entry, part WorldPart, audio *recordingAudio, models []buildEncoder, cache *PartCache) (buildPart, error) {
	channels := make([]ChannelPart, len(models))
	var jobs inferenceBatch
	limit := maxFrames
	for i, model := range models {
		part, err := loadOrExtractChannel(model, audio, cache)
		if err != nil {
			if jobs.capture(err) {
				continue
			}
			return buildPart{}, fmt.Errorf("extract %q: %w", model.meta.ID, err)
		}
		channels[i] = part
		// A convolutional encoder can produce one fewer row at the trailing edge.
		if part.RawFrames == 0 {
			limit = 0
		} else {
			limit = min(limit, part.RawFrames+1)
		}
	}
	if jobs.pending {
		return buildPart{}, &jobs.need
	}
	if limit == 0 {
		return buildPart{}, nil
	}
	// WORLD cache positions are monotonic, so incompatible positions form a suffix.
	keep := 0
	for keep < len(part.Position) && int(part.Position[keep]) < limit {
		keep++
	}
	part.Usable, part.UsableFrames = keep > 0, keep
	part.Position = part.Position[:keep]
	part.Spectrum = part.Spectrum[:keep*SubFrames*SpectrumDims]
	part.Aperiodicity = part.Aperiodicity[:keep*SubFrames*part.APBands]
	part.F0 = part.F0[:keep*SubFrames]
	out := buildPart{WorldPart: part, channels: make([][]float32, len(channels))}
	for c, channel := range channels {
		out.channels[c] = make([]float32, keep*channel.Dims)
		for f, p := range part.Position {
			copy(out.channels[c][f*channel.Dims:], channel.row(int(p)))
		}
	}
	return out, nil
}

type recordingAudio struct {
	data     []byte
	samples  []float64
	rate     int
	reversed bool
	wav16k   []float32
}

func readRecording(path string, reversed bool) (*recordingAudio, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	pcm, err := wav.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	samples := make([]float64, len(pcm.Data)/pcm.Channels)
	if pcm.SampleRate > maxRate || float64(len(samples)) < MinimumFileSec*float64(pcm.SampleRate) {
		return nil, errors.New("index: WAV is too short or has an unsupported sample rate")
	}
	for i := range samples {
		var sum float64
		for _, value := range pcm.Data[i*pcm.Channels : (i+1)*pcm.Channels] {
			sum += float64(value)
		}
		samples[i] = sum / (32768 * float64(pcm.Channels))
	}
	if reversed {
		slices.Reverse(samples)
	}
	return &recordingAudio{data: data, samples: samples, rate: pcm.SampleRate, reversed: reversed}, nil
}

func (audio *recordingAudio) resample(rate int) []float32 {
	input := make([]float32, len(audio.samples))
	for i, value := range audio.samples {
		input[i] = float32(value)
	}
	if rate == audio.rate {
		return input
	}
	return resample(input, audio.rate, rate)
}

func loadOrExtractChannel(model buildEncoder, audio *recordingAudio, cache *PartCache) (ChannelPart, error) {
	var key string
	if cache != nil {
		key = channelKey(audio.data, model.meta.ID, audio.reversed)
		if part, ok := cache.loadChannel(key, model.meta.Dims); ok {
			return part, nil
		}
	}
	if audio.wav16k == nil {
		audio.wav16k = audio.resample(encoder.SampleRate)
	}
	values, frames, err := model.Extract(audio.wav16k)
	if err != nil {
		return ChannelPart{}, err
	}
	n, ok := arrayLength(frames, model.meta.Dims, 4)
	if !ok || frames > maxFrames || len(values) != n {
		return ChannelPart{}, fmt.Errorf("invalid encoder output (%d frames, %d dimensions, %d values)", frames, model.meta.Dims, len(values))
	}
	part := ChannelPart{RawFrames: frames, Dims: model.meta.Dims, Values: values}
	if cache != nil {
		cache.saveChannel(key, part)
	}
	return part, nil
}

func (part ChannelPart) row(position int) []float32 {
	start := min(position, part.RawFrames-1) * part.Dims
	return part.Values[start : start+part.Dims]
}

func loadOrAnalyzeWorld(world World, audio *recordingAudio, cache *PartCache, rate int, startMS, endMS float64) (WorldPart, error) {
	var key string
	if cache != nil {
		key = worldKey(audio.data, rate, startMS, endMS, audio.reversed)
		if part, ok := cache.loadWorld(key, rate); ok {
			return part, nil
		}
	}
	part, err := analyzeWorld(world, audio, rate, startMS, endMS)
	if err == nil && cache != nil {
		cache.saveWorld(key, part)
	}
	return part, err
}

func analyzeWorld(world World, audio *recordingAudio, rate int, startMS, endMS float64) (WorldPart, error) {
	samples := audio.samples
	if rate != audio.rate {
		resampled := audio.resample(rate)
		samples = make([]float64, len(resampled))
		for i, value := range resampled {
			samples[i] = float64(value)
		}
	}
	f0, spectrum, ap, fftSize, err := world.Analyze(samples, rate, WorldFrameMS, D4CThreshold)
	if err != nil {
		return WorldPart{}, err
	}
	if !validWorldShape(rate, fftSize, 0) {
		return WorldPart{}, fmt.Errorf("index: WORLD returned invalid FFT size %d", fftSize)
	}
	frames := len(f0) / SubFrames
	rows := frames * SubFrames
	bins := fftSize/2 + 1
	worldLen, worldOK := arrayLength(rows, bins, 8)
	codeLen, codeOK := arrayLength(rows, SpectrumDims, 8)
	if frames > maxFrames || !worldOK || !codeOK || len(spectrum) < worldLen || len(ap) < worldLen {
		return WorldPart{}, errors.New("index: WORLD analysis rows do not match")
	}
	codec := worldcodec.Acquire(rate, fftSize, SpectrumDims)
	defer worldcodec.Release(codec)
	part := WorldPart{Rate: rate, FFTSize: fftSize, APBands: codec.APBands()}
	codes := make([]float64, codeLen)
	levels := make([]float64, rows)
	for row := range rows {
		code := codes[row*SpectrumDims : (row+1)*SpectrumDims]
		codec.CodeSpectrum(spectrum[row*bins:(row+1)*bins], code)
		levels[row] = code[0]
	}
	quietCut := worldcodec.Percentile(levels, 95) - QuietMarginC0
	consCut := quietCut - 3.0
	hfLo := max(0, int(math.Floor(4000.0*float64(fftSize)/float64(rate))))
	hfHi := min(bins-1, int(math.Ceil(8000.0*float64(fftSize)/float64(rate))))
	lfLo := max(0, int(math.Floor(100.0*float64(fftSize)/float64(rate))))
	lfHi := min(bins-1, int(math.Ceil(2000.0*float64(fftSize)/float64(rate))))
	apCode := make([]float64, part.APBands)
	for frame := range frames {
		center := (float64(frame) + 0.5) * FrameMS
		if center < startMS || center >= endMS {
			continue
		}
		first := frame * SubFrames
		loud := false
		for row := first; row < first+SubFrames; row++ {
			if levels[row] >= quietCut {
				loud = true
				break
			}
			if f0[row] <= 0 && levels[row] >= consCut && hfHi >= hfLo && lfHi >= lfLo {
				spRow := spectrum[row*bins : (row+1)*bins]
				var hf, lf float64
				for b := hfLo; b <= hfHi; b++ {
					hf += spRow[b]
				}
				for b := lfLo; b <= lfHi; b++ {
					lf += spRow[b]
				}
				hf /= float64(hfHi - hfLo + 1)
				lf /= float64(lfHi - lfLo + 1)
				if hf > 1e-6 && hf > 0.20*lf {
					loud = true
					break
				}
			}
		}
		if !loud {
			continue
		}
		part.Position = append(part.Position, int32(frame))
		for row := first; row < first+SubFrames; row++ {
			for _, value := range codes[row*SpectrumDims : (row+1)*SpectrumDims] {
				part.Spectrum = append(part.Spectrum, float32(value))
			}
			codec.CodeAperiodicity(ap[row*bins:(row+1)*bins], apCode)
			for _, value := range apCode {
				part.Aperiodicity = append(part.Aperiodicity, float32(value))
			}
			part.F0 = append(part.F0, float32(f0[row]))
		}
	}
	part.UsableFrames = len(part.Position)
	part.Usable = part.UsableFrames > 0
	return part, nil
}

func AddChannel(idx *Index, enc encoder.Encoder, cache *PartCache, progress func(done, total int)) error {
	if idx == nil {
		return errors.New("index: nil index")
	}
	idx.packedMu.Lock()
	err := idx.Validate()
	idx.packedMu.Unlock()
	if err != nil {
		return err
	}
	model, err := describeEncoder(enc)
	if err != nil {
		return err
	}
	if len(idx.Files) == 0 {
		return errors.New("index: cannot add a channel without recording paths")
	}
	n, ok := arrayLength(idx.Frames, model.meta.Dims, 4)
	if !ok {
		return errors.New("index: channel dimensions overflow")
	}
	rows := make([][]int, len(idx.Files))
	for f, id := range idx.FileID {
		if idx.Position[f] < 0 {
			return fmt.Errorf("index: frame %d has invalid position %d", f, idx.Position[f])
		}
		rows[id] = append(rows[id], f)
	}
	values := make([]float32, n)
	_, err = processFiles(len(idx.Files), progress, func(i int) (struct{}, error) {
		var result struct{}
		if len(rows[i]) == 0 {
			return result, nil
		}
		path := idx.Files[i].Path
		audio, err := readRecording(path, idx.Files[i].Reversed)
		if err != nil {
			return result, fmt.Errorf("%s: %w", path, err)
		}
		part, err := loadOrExtractChannel(model, audio, cache)
		if err != nil {
			return result, fmt.Errorf("%s: extract %q: %w", path, model.meta.ID, err)
		}
		if part.RawFrames == 0 {
			return result, fmt.Errorf("%s: encoder %q returned no frames", path, model.meta.ID)
		}
		for _, f := range rows[i] {
			copy(values[f*part.Dims:], part.row(int(idx.Position[f])))
		}
		return result, nil
	})
	if err != nil {
		return err
	}
	values = normalizedChannel(values, idx.Frames, model.meta.Dims)
	idx.packedMu.Lock()
	defer idx.packedMu.Unlock()
	idx.Channels[model.meta.ID] = values
	for i, ch := range idx.Header.Channels {
		if ch.ID == model.meta.ID {
			idx.Header.Channels[i] = model.meta
			idx.resetPacked()
			return nil
		}
	}
	idx.Header.Channels = append(idx.Header.Channels, model.meta)
	idx.resetPacked()
	return nil
}

type inferenceBatch struct {
	pending bool
	need    encoder.NeedInference
	seen    map[[2]string]bool
}

func (batch *inferenceBatch) capture(err error) bool {
	var need *encoder.NeedInference
	if !errors.As(err, &need) {
		return false
	}
	batch.pending = true
	if batch.seen == nil {
		batch.seen = make(map[[2]string]bool)
	}
	for _, job := range need.Jobs {
		key := [2]string{job.EncoderID, job.Key}
		if !batch.seen[key] {
			batch.seen[key] = true
			batch.need.Jobs = append(batch.need.Jobs, job)
		}
	}
	return true
}

func processFiles[T any](total int, progress func(done, total int), work func(int) (T, error)) ([]T, error) {
	return processFilesContext(context.Background(), total, progress, work)
}

func processFilesContext[T any](ctx context.Context, total int, progress func(done, total int), work func(int) (T, error)) ([]T, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	results, errs := make([]T, total), make([]error, total)
	var mu sync.Mutex
	done := 0
	var wg sync.WaitGroup
	workers := min(runtime.GOMAXPROCS(0), total)
	for worker := range workers {
		wg.Go(func() {
			for i := worker; i < total; i += workers {
				if ctx.Err() != nil {
					return
				}
				results[i], errs[i] = work(i)
				if progress != nil {
					mu.Lock()
					done++
					progress(done, total)
					mu.Unlock()
				}
			}
		})
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var jobs inferenceBatch
	for _, err := range errs {
		if err != nil && !jobs.capture(err) {
			return nil, err
		}
	}
	if jobs.pending {
		return nil, &jobs.need
	}
	return results, nil
}
