package index

import (
	"math"
	"reflect"
	"slices"
	"testing"

	"github.com/yh2237/UtauIDX/internal/worldcodec"
)

func TestNormalizedChannelMatchesRoundTrip(t *testing.T) {
	for _, dims := range []int{1, 4, 256, 768} {
		values := make([]float32, 7*dims)
		for i := range values {
			values[i] = float32(math.Sin(float64(i)*.17)) * float32(i%13)
		}
		for i := 3 * dims; i < 4 * dims; i++ {
			values[i] = 0
		}
		want := worldcodec.NormalizeRows(values, 7, dims)
		want = QuantizeRoundTrip(want, dims)
		normalizeChannelRows(want, dims)
		got := normalizedChannel(slices.Clone(values), 7, dims)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("normalization differs at %d dimensions", dims)
		}
	}
}
