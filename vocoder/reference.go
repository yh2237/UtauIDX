package vocoder

import (
	"fmt"
	"math"
	"slices"

	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/internal/worldcodec"
	"github.com/yh2237/gograd/dsp"
)

const analysisRate = 44100

type ReferenceAnalysis struct {
	Frames      int
	SampleRate  int
	FFTSize     int
	F0          []float64 // 5 ms F0 in Hz
	SafeRefAP   []float32 // 5 ms sibilant detection
	Levels      []float64 // 5 ms dB relative to p95
	MouthStatic []float32 // 12 values per 20 ms frame
	MouthDelta  []float32 // 12 values per 20 ms frame
	IsUV20      []bool    // 20 ms unvoiced mask derived from spectral energy
	WorldAudio  []float64 // optional 1x WORLD resynthesis at SampleRate (populated by AnalyzeReferenceWithResynth)
}

// Voiced20ms uses the same F0 gating as synthesis.
func (a ReferenceAnalysis) Voiced20ms(useSafeRefAP bool) []bool {
	f0 := slices.Clone(a.F0)
	if useSafeRefAP {
		for row, ap := range a.SafeRefAP[:min(len(a.SafeRefAP), len(f0))] {
			if ap >= 0.5 {
				f0[row] = 0
			}
		}
	}
	return worldcodec.FrameVoicing(f0)
}

// AnalyzeReference extracts levels, pitch, sibilant cues, and Mouth features.
func AnalyzeReference(world index.World, refSamples []float64, refRate int, frames int, externalF0 []float32, externalF0FrameMS float64) (ReferenceAnalysis, error) {
	return analyzeReference(world, refSamples, refRate, frames, externalF0, externalF0FrameMS, false)
}

// AnalyzeReferenceWithResynth runs AnalyzeReference and also produces a 1x WORLD
// resynthesis of the reference audio (stored in WorldAudio at SampleRate) for
// domain-matched feature extraction against WORLD-rendered babble lanes.
func AnalyzeReferenceWithResynth(world index.World, refSamples []float64, refRate int, frames int, externalF0 []float32, externalF0FrameMS float64) (ReferenceAnalysis, error) {
	return analyzeReference(world, refSamples, refRate, frames, externalF0, externalF0FrameMS, true)
}

func analyzeReference(world index.World, refSamples []float64, refRate int, frames int, externalF0 []float32, externalF0FrameMS float64, resynth bool) (ReferenceAnalysis, error) {
	if world == nil || len(refSamples) == 0 || refRate <= 0 || frames <= 0 ||
		frames > math.MaxInt/(worldcodec.SubFrames*worldcodec.MouthDims) {
		return ReferenceAnalysis{}, fmt.Errorf("vocoder: invalid reference analysis input")
	}
	if len(externalF0) > 0 && (!finite(externalF0FrameMS) || externalF0FrameMS <= 0) {
		return ReferenceAnalysis{}, fmt.Errorf("vocoder: invalid external F0 frame period")
	}
	rows := frames * worldcodec.SubFrames
	levels := ReferenceLevels(refSamples, refRate, rows)
	x44 := refSamples
	if refRate != analysisRate {
		x := make([]float32, len(refSamples))
		for i, v := range refSamples {
			x[i] = float32(v)
		}
		resampled := dsp.Resample(x, refRate, analysisRate)
		x44 = make([]float64, len(resampled))
		for i, v := range resampled {
			x44[i] = float64(v)
		}
	}
	harvestF0, spectrum, ap, fftSize, err := world.Analyze(x44, analysisRate, worldcodec.WorldFrameMS, index.D4CThreshold)
	if err != nil {
		return ReferenceAnalysis{}, fmt.Errorf("vocoder: analyze reference: %w", err)
	}
	bins := fftSize/2 + 1
	available := min(rows, len(harvestF0))
	if fftSize < 2 || fftSize%2 != 0 || available == 0 || available > len(spectrum)/bins || available > len(ap)/bins {
		return ReferenceAnalysis{}, fmt.Errorf("vocoder: invalid WORLD reference analysis shape")
	}

	type bandMask struct{ ap, low, high bool }
	masks := make([]bandMask, bins)
	var apBins int
	for b := range bins {
		hz := float64(b) * analysisRate / float64(fftSize)
		masks[b] = bandMask{hz >= 100 && hz < 3000, hz >= 100 && hz < 900, hz >= 2800 && hz < 10000}
		if masks[b].ap {
			apBins++
		}
	}
	codec := worldcodec.New(analysisRate, fftSize, worldcodec.SpectrumDims)
	var code [worldcodec.SpectrumDims]float64
	spRow := make([]float64, bins)
	hiDB := make([]float64, rows)
	uvRaw := make([]bool, rows)
	safeAP := make([]float32, rows)
	mouth := make([]float64, frames*worldcodec.MouthDims)
	for row := range rows {
		src := min(row, available-1) * bins
		low, high, ap03 := 1e-12, 1e-12, 0.0
		for b, mask := range masks {
			power := spectrum[src+b]
			spRow[b] = max(power, 1e-30)
			if mask.low {
				low += power
			}
			if mask.high {
				high += power
			}
			if mask.ap {
				ap03 += ap[src+b]
			}
		}
		ap03 /= float64(max(apBins, 1))
		hiDB[row] = 10 * math.Log10(high/low)
		uvRaw[row] = hiDB[row] > 4 && levels[row] > -32 && ap03 > 0.65
		safeAP[row] = 0.10
		if ap03 > 0.50 {
			safeAP[row] = 0.45
		}

		codec.CodeSpectrum(spRow, code[:])
		offset := (row / worldcodec.SubFrames) * worldcodec.MouthDims
		for d := range worldcodec.MouthDims {
			mouth[offset+d] += code[d+2] / worldcodec.SubFrames
		}
	}
	for row, uv := range uvRaw {
		if uv && ((row > 0 && uvRaw[row-1]) || (row+1 < rows && uvRaw[row+1])) {
			safeAP[row] = 0.90
		}
	}
	isUV20 := make([]bool, frames)
	voiced20 := make([]bool, frames)
	for frame := range frames {
		start := frame * worldcodec.SubFrames
		slope := sum(hiDB[start:start+worldcodec.SubFrames]) / worldcodec.SubFrames
		level := sum(levels[start:start+worldcodec.SubFrames]) / worldcodec.SubFrames
		isUV20[frame] = slope > 2 && level > -32
		voiced20[frame] = !isUV20[frame]
	}
	static, delta := worldcodec.ComputeQueryMouth(mouth, frames, voiced20)
	f0 := make([]float64, rows)
	if len(externalF0) > 0 {
		f0 = ReferenceF0(externalF0, externalF0FrameMS, frames)
	} else {
		copy(f0, harvestF0)
	}
	FillVoicedByLevel(f0, levels, -35)
	var worldAudio []float64
	if resynth {
		syn, err := world.Synthesize(harvestF0, spectrum, ap, fftSize, analysisRate, worldcodec.WorldFrameMS)
		if err != nil {
			return ReferenceAnalysis{}, fmt.Errorf("vocoder: resynthesize reference: %w", err)
		}
		worldAudio = syn
	}
	return ReferenceAnalysis{
		Frames: frames, SampleRate: analysisRate, FFTSize: fftSize,
		F0: f0, SafeRefAP: safeAP, Levels: levels,
		MouthStatic: static, MouthDelta: delta, IsUV20: isUV20,
		WorldAudio: worldAudio,
	}, nil
}

// ReferenceLevels computes p95-relative energy over three 5 ms hops.
func ReferenceLevels(samples []float64, sampleRate, rows int) []float64 {
	if rows <= 0 {
		return nil
	}
	levels := make([]float64, rows)
	hop := sampleRate / (1000 / int(worldcodec.WorldFrameMS))
	if hop <= 0 {
		return levels
	}
	for row := range rows {
		var energy float64
		first, last := max(0, (row-1)*hop), min(len(samples), (row+2)*hop)
		for i := first; i < last; i++ {
			energy += samples[i] * samples[i]
		}
		levels[row] = 10 * math.Log10(energy/(3*float64(hop))+1e-12)
	}
	peak := worldcodec.Percentile(levels, 95)
	for i := range levels {
		levels[i] -= peak
	}
	return levels
}

// ReferenceF0 smooths log pitch within contiguous voiced islands (7.5 ms sigma)
// and interpolates it to the 5 ms WORLD grid without bleeding across unvoiced gaps.
func ReferenceF0(f0 []float32, f0FrameMS float64, frames int) []float64 {
	if frames <= 0 || frames > math.MaxInt/worldcodec.SubFrames {
		return nil
	}
	out := make([]float64, frames*worldcodec.SubFrames)
	if len(f0) == 0 || f0FrameMS <= 0 || !finite(f0FrameMS) {
		return out
	}
	n := len(f0)
	logSmoothed := make([]float64, n)
	voiced := make([]float64, n)
	sigmaSteps := 7.5 / f0FrameMS
	for i := 0; i < n; {
		if f0[i] <= 60 {
			i++
			continue
		}
		j := i
		for j < n && f0[j] > 60 {
			voiced[j] = 1
			j++
		}
		seg := make([]float64, j-i)
		for k := i; k < j; k++ {
			seg[k-i] = math.Log(float64(f0[k]))
		}
		sm := worldcodec.GaussianFilter(seg, sigmaSteps)
		for k := i; k < j; k++ {
			logSmoothed[k] = sm[k-i]
		}
		i = j
	}
	for r := range out {
		t := float64(r) * worldcodec.WorldFrameMS / f0FrameMS
		i0 := min(max(int(math.Floor(t)), 0), n-1)
		i1 := min(i0+1, n-1)
		frac := max(0, min(1, t-float64(i0)))
		if voiced[i0]*(1-frac)+voiced[i1]*frac > 0.5 {
			var lf float64
			switch {
			case voiced[i0] > 0.5 && voiced[i1] > 0.5:
				lf = logSmoothed[i0]*(1-frac) + logSmoothed[i1]*frac
			case voiced[i0] > 0.5:
				lf = logSmoothed[i0]
			default:
				lf = logSmoothed[i1]
			}
			out[r] = math.Exp(lf)
		}
	}
	return out
}

// FillVoicedByLevel fills pitch gaps above thresholdDB using neighboring voiced rows.
func FillVoicedByLevel(f0, levels []float64, thresholdDB float64) {
	if len(levels) < len(f0) {
		return
	}
	previous := -1
	for i := range f0 {
		if f0[i] <= 0 {
			continue
		}
		if previous >= 0 {
			for k := previous + 1; k < i; k++ {
				if levels[k] > thresholdDB {
					f0[k] = f0[previous] + (f0[i]-f0[previous])*float64(k-previous)/float64(i-previous)
				}
			}
		}
		previous = i
	}
	if previous >= 0 {
		for k := previous + 1; k < len(f0) && levels[k] > thresholdDB; k++ {
			f0[k] = f0[previous]
		}
	}
}

// OutputF0 shifts the median to centerHz and scales deviations in log frequency.
func OutputF0(reference []float64, defaultCenterHz, centerHz, scale float64) []float64 {
	if centerHz <= 0 {
		centerHz = defaultCenterHz
	}
	var voiced []float64
	for _, v := range reference {
		if v > 0 {
			voiced = append(voiced, v)
		}
	}
	out := make([]float64, len(reference))
	if len(voiced) == 0 {
		return out
	}
	median := worldcodec.Percentile(voiced, 50)
	for i, v := range reference {
		if v > 0 {
			out[i] = centerHz * math.Exp(scale*math.Log(math.Max(v, 1)/median))
		}
	}
	return out
}
