package speechpool

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/yh2237/audiodsp/wav"
)

// GenerateOLABabble renders deterministic time-domain OLA/WSOLA phrases from a voicebank
// without passing audio through a vocoder, preserving raw consonant transients and harmonics.
// Unlike GenerateBabble, opts.Renderer and opts.World are not required.
func GenerateOLABabble(ctx context.Context, opts BabbleOptions) (BabbleSummary, error) {
	if err := ctx.Err(); err != nil {
		return BabbleSummary{}, err
	}
	if opts.OutDir == "" {
		return BabbleSummary{}, errors.New("ola babble requires an output directory")
	}
	targetSec := opts.TargetSec
	if targetSec <= 0 {
		targetSec = 90.0
	}
	if math.IsNaN(targetSec) || math.IsInf(targetSec, 0) {
		return BabbleSummary{}, errors.New("ola babble duration must be finite")
	}

	units, totalEntries, sampleRate, err := loadBankUnitsForPaths(opts.BankDir, opts.SourcePaths)
	if err != nil {
		return BabbleSummary{}, err
	}
	if len(units) < 4 {
		return BabbleSummary{}, fmt.Errorf("too few usable units in %s: %d", opts.BankDir, len(units))
	}

	paths := make([]string, len(units))
	for i, u := range units {
		paths[i] = u.Entry.Filename
	}
	wavCache := preloadBankWAV(paths)

	seed := opts.Seed
	if seed == 0 {
		seed = 137
	}
	mode, phrases := detectTopologyAndBuildPhrases(units, targetSec, seed)
	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return BabbleSummary{}, err
	}

	summary := BabbleSummary{
		Bank:            opts.BankDir,
		Mode:            mode,
		Topology:        mode,
		TotalOtoEntries: totalEntries,
		UsableUnits:     len(units),
		SampleRate:      sampleRate,
	}

	var renderedSec float64
	for _, steps := range phrases {
		if err := ctx.Err(); err != nil {
			return summary, err
		}
		samples := renderOLAPhrase(steps, wavCache, sampleRate)
		if len(samples) == 0 {
			continue
		}
		outPath := filepath.Join(opts.OutDir, fmt.Sprintf("ola_babble_%03d.wav", summary.Phrases))
		if err := wav.WriteFile(outPath, normalizedPCM16(samples, sampleRate, 0.10)); err != nil {
			return summary, err
		}
		summary.Files = append(summary.Files, outPath)
		summary.Phrases++
		renderedSec += float64(len(samples)) / float64(sampleRate)
		summary.TotalSec = math.Round(renderedSec*100) / 100
		if opts.Progress != nil {
			opts.Progress(summary.Phrases, len(phrases))
		}
	}
	return summary, ctx.Err()
}

// OLABabbleEntries returns one pool entry per rendered OLA babble phrase.
func OLABabbleEntries(summary BabbleSummary) []Entry {
	entries := make([]Entry, len(summary.Files))
	for i, path := range summary.Files {
		entries[i] = Entry{Path: path, Layer: LayerOLABabble}
	}
	return entries
}

func renderOLAPhrase(steps []babbleStep, wavCache map[string]*wavCacheEntry, sr int) []float64 {
	lead := max(1, int(math.Round(float64(sr)*0.040)))
	xfadeSamples := max(8, int(math.Round(float64(sr)*0.020)))
	searchWin := max(4, int(math.Round(float64(sr)*0.005)))
	fadeOutSamples := max(4, int(math.Round(float64(sr)*0.015)))
	fadeInSamples := max(4, int(math.Round(float64(sr)*0.005)))

	buf := make([]float64, lead)
	justPaused := true
	hasAudio := false

	for _, st := range steps {
		if st.Pause || st.Unit == nil {
			if !justPaused {
				fo := min(fadeOutSamples, len(buf))
				for k := range fo {
					buf[len(buf)-fo+k] *= math.Cos(0.5 * math.Pi * float64(k) / float64(fo))
				}
			}
			pauseLen := max(1, int(math.Round(st.DurationMS*float64(sr)/1000.0)))
			buf = append(buf, make([]float64, pauseLen)...)
			justPaused = true
			continue
		}
		wc := wavCache[st.Unit.Entry.Filename]
		if wc == nil || wc.SampleRate != sr || len(wc.Samples) == 0 {
			continue
		}
		seg := renderOLAUnit(*st.Unit, wc.Samples, sr, st.DurationMS)
		if len(seg) < xfadeSamples*2 {
			continue
		}
		var ss float64
		for _, v := range seg {
			ss += v * v
		}
		rms := math.Sqrt(ss/float64(len(seg)) + 1e-12)
		gain := math.Max(0.5, math.Min(2.0, 0.10/rms))
		for i := range seg {
			seg[i] *= gain
		}

		hasAudio = true
		if justPaused || len(buf) < xfadeSamples+searchWin {
			fi := min(fadeInSamples, len(seg))
			for k := range fi {
				seg[k] *= math.Sin(0.5 * math.Pi * float64(k) / float64(fi))
			}
			buf = append(buf, seg...)
			justPaused = false
			continue
		}

		xf := min(xfadeSamples, len(seg)/3)
		bestShift := 0
		bestCorr := -1e9
		for shift := -searchWin; shift <= searchWin; shift += 2 {
			bStart := len(buf) - xf + shift
			if bStart < 0 || bStart+xf > len(buf) {
				continue
			}
			var dot, na, nb float64
			for k := 0; k < xf; k += 2 {
				a := buf[bStart+k]
				b := seg[k]
				dot += a * b
				na += a * a
				nb += b * b
			}
			c := dot / (math.Sqrt(na*nb) + 1e-12)
			if c > bestCorr {
				bestCorr = c
				bestShift = shift
			}
		}
		bStart := len(buf) - xf + bestShift
		if bStart < 0 || bStart+xf > len(buf) {
			bStart = len(buf) - xf
		}
		buf = buf[:bStart+xf]
		for k := range xf {
			t := float64(k) / float64(xf)
			gA := math.Cos(0.5 * math.Pi * t)
			gB := math.Sin(0.5 * math.Pi * t)
			buf[bStart+k] = buf[bStart+k]*gA + seg[k]*gB
		}
		buf = append(buf, seg[xf:]...)
	}

	if !hasAudio {
		return nil
	}
	fo := min(fadeOutSamples, len(buf))
	for k := range fo {
		buf[len(buf)-fo+k] *= math.Cos(0.5 * math.Pi * float64(k) / float64(fo))
	}
	buf = append(buf, make([]float64, lead)...)
	return buf
}

// renderOLAUnit copies the fixed/consonant region verbatim and adjusts only the vowel tail with WSOLA.
func renderOLAUnit(u babbleUnit, samples []float64, sr int, targetDurMS float64) []float64 {
	endMS := SourceEndMS(u.DurMS, u.Entry.Offset, u.Entry.Blank)
	sIdx := max(0, int(math.Round(u.Entry.Offset*float64(sr)/1000.0)))
	eIdx := min(len(samples), int(math.Round(endMS*float64(sr)/1000.0)))
	if eIdx <= sIdx {
		return nil
	}
	consMS := max(u.Entry.Fixed, u.Entry.Preutterance)
	if consMS > u.SegMS*0.7 {
		consMS = u.SegMS * 0.7
	}
	if consMS < 0 {
		consMS = 0
	}
	consSamples := int(math.Round(consMS * float64(sr) / 1000.0))
	consEnd := min(eIdx, sIdx+consSamples)

	targetSamples := int(math.Round(targetDurMS * float64(sr) / 1000.0))
	minTarget := (consEnd - sIdx) + int(float64(sr)*0.025)
	if targetSamples < minTarget {
		targetSamples = minTarget
	}
	vowelTarget := targetSamples - (consEnd - sIdx)

	out := make([]float64, 0, targetSamples)
	out = append(out, samples[sIdx:consEnd]...)
	if vowelTarget > 0 && consEnd < eIdx {
		out = append(out, wsolaStretch(samples, consEnd, eIdx, vowelTarget, sr)...)
	}
	return out
}

func wsolaStretch(src []float64, start, end, targetLen, sr int) []float64 {
	inLen := end - start
	if targetLen <= 0 || inLen <= 0 {
		return nil
	}
	if inLen <= 64 || targetLen <= inLen {
		out := make([]float64, targetLen)
		for i := range targetLen {
			out[i] = src[start+min(inLen-1, i)]
		}
		return out
	}
	win := int(math.Round(float64(sr) * 0.024))
	if win%2 == 1 {
		win++
	}
	if win < 32 {
		win = 32
	}
	if win >= inLen {
		out := make([]float64, targetLen)
		for i := range targetLen {
			out[i] = src[start+min(inLen-1, i)]
		}
		return out
	}
	hop := win / 2
	search := max(2, int(math.Round(float64(sr)*0.006)))

	hann := make([]float64, win)
	for i := range win {
		hann[i] = 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(win)))
	}
	out := make([]float64, targetLen+win)
	wsum := make([]float64, targetLen+win)

	ratio := float64(max(1, inLen-win)) / float64(max(1, targetLen-win))
	prevEnd := start

	for outPos := 0; outPos < targetLen; outPos += hop {
		nominal := start + int(math.Round(float64(outPos)*ratio))
		nominal = max(start, min(end-win, nominal))
		bestPos := nominal
		if outPos > 0 && inLen > win+search*2 {
			refStart := max(start, min(end-hop, prevEnd))
			bestCorr := -1e9
			lo := max(start, nominal-search)
			hi := min(end-win, nominal+search)
			for cand := lo; cand <= hi; cand += 2 {
				var dot, na, nb float64
				for k := 0; k < hop; k += 2 {
					a := src[refStart+k]
					b := src[cand+k]
					dot += a * b
					na += a * a
					nb += b * b
				}
				corr := dot / (math.Sqrt(na*nb) + 1e-12)
				if corr > bestCorr {
					bestCorr = corr
					bestPos = cand
				}
			}
		}
		for k := range win {
			w := hann[k]
			out[outPos+k] += src[bestPos+k] * w
			wsum[outPos+k] += w
		}
		prevEnd = bestPos + hop
	}
	res := make([]float64, targetLen)
	for i := range targetLen {
		if wsum[i] > 1e-6 {
			res[i] = out[i] / wsum[i]
		} else {
			res[i] = src[start+min(inLen-1, i)]
		}
	}
	return res
}
