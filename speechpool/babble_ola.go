package speechpool

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/yh2237/audiodsp/stretch"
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

type olaClip struct {
	samples    []float64
	attack     int
	voicedHead bool
	voicedTail int
}

func olaSamplesAt(ms float64, sr int) int {
	return max(0, int(math.Round(ms*float64(sr)/1000.0)))
}

func olaRMS(s []float64) float64 {
	if len(s) == 0 {
		return 0
	}
	var energy float64
	for _, v := range s {
		energy += v * v
	}
	return math.Sqrt(energy / float64(len(s)))
}

func olaRaisedCosine(i, width int) float64 {
	if width < 2 {
		return 0
	}
	return 0.5 - 0.5*math.Cos(math.Pi*float64(i)/float64(width-1))
}

func olaFadeTail(buf []float64, n int) {
	if len(buf) == 0 || n <= 0 {
		return
	}
	tail := buf[len(buf)-min(n, len(buf)):]
	for i := range tail {
		tail[i] *= olaRaisedCosine(len(tail)-1-i, len(tail))
	}
}

func olaNormCorr(a, b []float64) float64 {
	var dot, aa, bb float64
	for i, x := range a {
		y := b[i]
		dot += x * y
		aa += x * x
		bb += y * y
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	c := dot / math.Sqrt(aa*bb)
	if math.IsNaN(c) || math.IsInf(c, 0) {
		return 0
	}
	return c
}

// olaJoinLag searches symmetric [-search, +search] lags between tail and head.
// Negative lag drops tail samples; positive lag skips head samples.
func olaJoinLag(tail, head []float64, overlap, search int) int {
	if overlap <= 0 || len(tail) < overlap || len(head) < overlap {
		return 0
	}
	best, score := 0, olaNormCorr(tail[len(tail)-overlap:], head[:overlap])
	lo := -min(search, len(tail)-overlap)
	hi := min(search, len(head)-overlap)
	for shift := lo; shift <= hi; shift++ {
		tailEnd, headStart := len(tail)+min(shift, 0), max(shift, 0)
		c := olaNormCorr(tail[tailEnd-overlap:tailEnd], head[headStart:headStart+overlap])
		absShift, absBest := max(shift, -shift), max(best, -best)
		if c > score+1e-12 || (math.Abs(c-score) <= 1e-12 && (absShift < absBest || (absShift == absBest && shift < best))) {
			best, score = shift, c
		}
	}
	if score < 0.5 {
		return 0
	}
	return best
}

func olaOverlap(tail []float64, clip olaClip, sr int) (overlap, lag int) {
	if clip.voicedHead {
		overlap = min(olaSamplesAt(10, sr), len(tail), len(clip.samples)/3)
		return overlap, olaJoinLag(tail, clip.samples, overlap, olaSamplesAt(5, sr))
	}
	return min(olaSamplesAt(4, sr), len(tail), clip.attack), 0
}

func appendOLA(dst []float64, clip olaClip, overlap, lag int) []float64 {
	tailDrop, headSkip := max(0, -lag), max(0, lag)
	dst = dst[:len(dst)-tailDrop]
	src := clip.samples[headSkip:]
	for i := range overlap {
		w := olaRaisedCosine(i, overlap)
		at := len(dst) - overlap + i
		dst[at] += w * (src[i] - dst[at])
	}
	return append(dst, src[overlap:]...)
}

func joinOLAUnit(buf []float64, clip olaClip, prevTail, sr int) []float64 {
	if len(clip.samples) == 0 {
		return buf
	}
	tailWindow := buf[len(buf)-min(prevTail, len(buf)):]
	overlap, lag := olaOverlap(tailWindow, clip, sr)
	if overlap < 2 {
		if clip.voicedHead {
			width := min(olaSamplesAt(5, sr), len(clip.samples))
			for i := range width {
				clip.samples[i] *= olaRaisedCosine(i, width)
			}
		} else {
			// Bridge to the first sample in quiet pre-roll when the consonant onset begins at the cut.
			width := max(2, olaSamplesAt(2, sr))
			olaFadeTail(buf, width)
			first := clip.samples[0]
			for i := range width {
				buf = append(buf, olaRaisedCosine(i, width)*first)
			}
		}
		return append(buf, clip.samples...)
	}
	return appendOLA(buf, clip, overlap, lag)
}

func renderOLAPhrase(steps []babbleStep, wavCache map[string]*wavCacheEntry, sr int) []float64 {
	lead := max(1, olaSamplesAt(40, sr))
	fadeOutSamples := max(4, olaSamplesAt(15, sr))
	fadeInSamples := max(4, olaSamplesAt(5, sr))

	buf := make([]float64, lead)
	prevTail := 0
	justPaused := true
	hasAudio := false

	for _, st := range steps {
		if st.Pause || st.Unit == nil {
			if !justPaused {
				olaFadeTail(buf, fadeOutSamples)
			}
			pauseLen := max(1, olaSamplesAt(st.DurationMS, sr))
			buf = append(buf, make([]float64, pauseLen)...)
			prevTail = 0
			justPaused = true
			continue
		}
		wc := wavCache[st.Unit.Entry.Filename]
		if wc == nil || wc.SampleRate != sr || len(wc.Samples) == 0 {
			continue
		}
		clip := renderOLAUnit(*st.Unit, wc.Samples, sr, st.DurationMS)
		if len(clip.samples) < max(8, olaSamplesAt(15, sr)) {
			continue
		}

		hasAudio = true
		if justPaused || prevTail < 2 {
			if clip.voicedHead {
				fi := min(fadeInSamples, len(clip.samples))
				for k := range fi {
					clip.samples[k] *= olaRaisedCosine(k, fi)
				}
			} else if clip.attack >= 2 {
				fi := min(olaSamplesAt(2, sr), clip.attack)
				for k := range fi {
					clip.samples[k] *= olaRaisedCosine(k, fi)
				}
			}
			before := len(buf)
			buf = append(buf, clip.samples...)
			prevTail = min(clip.voicedTail, len(buf)-before)
			justPaused = false
			continue
		}

		before := len(buf)
		buf = joinOLAUnit(buf, clip, prevTail, sr)
		prevTail = min(clip.voicedTail, max(0, len(buf)-before))
	}

	if !hasAudio {
		return nil
	}
	olaFadeTail(buf, fadeOutSamples)
	buf = append(buf, make([]float64, lead)...)
	return buf
}

// renderOLAUnit copies the fixed/consonant region verbatim and adjusts the vowel tail
// (both expansion and compression) with WSOLA and a short edge blend.
func renderOLAUnit(u babbleUnit, samples []float64, sr int, targetDurMS float64) olaClip {
	endMS := SourceEndMS(u.DurMS, u.Entry.Offset, u.Entry.Blank)
	sIdx := max(0, olaSamplesAt(u.Entry.Offset, sr))
	eIdx := min(len(samples), olaSamplesAt(endMS, sr))
	if eIdx <= sIdx {
		return olaClip{}
	}
	consMS := max(u.Entry.Fixed, u.Entry.Preutterance)
	if consMS > u.SegMS*0.7 {
		consMS = u.SegMS * 0.7
	}
	if consMS < 0 {
		consMS = 0
	}
	fixed := min(eIdx-sIdx, olaSamplesAt(consMS, sr))
	body := slices.Clone(samples[sIdx:eIdx])
	if fixed < len(body) {
		vowel := body[fixed:]
		target := max(olaSamplesAt(25, sr), olaSamplesAt(targetDurMS, sr)-fixed)
		if target != len(vowel) && target > 0 {
			retimed := stretch.WSOLA(vowel, target, sr)
			edge := min(olaSamplesAt(3, sr), len(retimed)/2, len(vowel)/2)
			for i := range edge {
				w := 1 - olaRaisedCosine(i, edge)
				retimed[i] += w * (vowel[i] - retimed[i])
				j, k := len(retimed)-1-i, len(vowel)-1-i
				retimed[j] += w * (vowel[k] - retimed[j])
			}
			body = append(body[:fixed], retimed...)
		}
	}

	level := olaRMS(body)
	gain := math.Max(0.5, math.Min(2.0, 0.10/math.Sqrt(level*level+1e-12)))
	for i := range body {
		body[i] *= gain
	}

	voicedHead, hasVoicedTail := classifyOLAUnitEdges(u)
	attack := min(len(body), olaSamplesAt(4, sr))
	threshold := max(0.003, 0.12*olaRMS(body))
	for i, x := range body[:attack] {
		if math.Abs(x) >= threshold {
			attack = i
			break
		}
	}
	clip := olaClip{samples: body, attack: attack, voicedHead: voicedHead}
	if hasVoicedTail {
		clip.voicedTail = max(0, len(body)-fixed)
	}
	return clip
}

func classifyOLAUnitEdges(u babbleUnit) (voicedHead, voicedTail bool) {
	if len(u.Tokens) == 0 {
		return false, false
	}
	first := strings.TrimRight(strings.ToLower(strings.Trim(u.Tokens[0], "*-・_")), "0123456789'-")
	last := strings.TrimRight(strings.ToLower(strings.Trim(u.Tokens[len(u.Tokens)-1], "*-・_")), "0123456789'-")
	if len(u.Tokens) == 1 {
		voicedHead = isOLAVowelToken(first)
		voicedTail = hasOLAVowelEnding(last)
		return voicedHead, voicedTail
	}
	// Multi-token (e.g. VCV "a ka" or English "a k"): leading vowel is voiced when preutterance covers it.
	voicedHead = isOLAVowelToken(first) && u.Entry.Preutterance >= 30
	voicedTail = hasOLAVowelEnding(last)
	return voicedHead, voicedTail
}

func isOLAVowelToken(tok string) bool {
	if tok == "" {
		return false
	}
	switch tok {
	case "a", "i", "u", "e", "o",
		"あ", "い", "う", "え", "お", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ",
		"ア", "イ", "ウ", "エ", "オ", "ァ", "ィ", "ゥ", "ェ", "ォ",
		"aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey",
		"ih", "iy", "ow", "oy", "uh", "uw", "a:", "i:", "u:", "e:", "o:":
		return true
	}
	return false
}

func hasOLAVowelEnding(tok string) bool {
	if tok == "" {
		return false
	}
	if isOLAVowelToken(tok) {
		return true
	}
	r, _ := utf8.DecodeLastRuneInString(tok)
	switch r {
	case 'a', 'i', 'u', 'e', 'o':
		return true
	}
	// Hiragana / Katakana CV moras end in a vowel except ん/ン and っ/ッ.
	if (r >= 'ぁ' && r <= 'ゔ' && r != 'ん' && r != 'っ') ||
		(r >= 'ァ' && r <= 'ヴ' && r != 'ン' && r != 'ッ') {
		return true
	}
	return false
}
