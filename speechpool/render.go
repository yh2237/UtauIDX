package speechpool

import "context"

// FramePeriodMS is the spacing of the F0 curve and analysis frames.
const FramePeriodMS = 10.0

// SourceEndMS returns the source segment's end. A negative blank specifies
// the segment length from the offset; otherwise it trims the source end.
func SourceEndMS(durMS, offsetMS, blankMS float64) float64 {
	if blankMS < 0 {
		return offsetMS - blankMS
	}
	return durMS - blankMS
}

type EnvelopePoint struct {
	XMS, Y float64
}

type BabbleUnit struct {
	CacheKey, Source                                  string
	PositionMS, SkipMS, LengthMS, FadeInMS, FadeOutMS float64
	OffsetMS, RequiredLengthMS, ConsonantMS, CutoffMS float64
	ConsonantVelocity, Volume, EnergyFactor           float64
	Envelope                                          []EnvelopePoint
}

type BabblePhrase struct {
	SampleRate int
	F0Curve    []float64
	Units      []BabbleUnit
}

type F0Analyzer interface {
	Analyze(samples []float64, sampleRate int, framePeriodMS, d4cThreshold float64) (f0, spectrum, aperiodicity []float64, fftSize int, err error)
}

type PhraseRenderer interface {
	RenderPhrase(ctx context.Context, phrase BabblePhrase) ([]float64, error)
}
