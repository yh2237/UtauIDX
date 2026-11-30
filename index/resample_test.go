package index

import (
	"math"
	"reflect"
	"testing"

	"github.com/yh2237/gograd/dsp"
)

func TestResampleMatchesDSP(t *testing.T) {
	for _, rates := range [][2]int{{44100, 16000}, {48000, 16000}, {22050, 16000}, {16000, 44100}, {16000, 16000}} {
		for _, length := range []int{1, 37, 319, 8001} {
			input := make([]float32, length)
			for i := range input {
				input[i] = float32(math.Sin(float64(i) * .123))
			}
			if got, want := resample(input, rates[0], rates[1]), dsp.Resample(input, rates[0], rates[1]); !reflect.DeepEqual(got, want) {
				t.Fatalf("resampling differs for %d to %d, %d samples", rates[0], rates[1], length)
			}
		}
	}
}

func TestResampleKernelCacheIsBounded(t *testing.T) {
	resampleKernelsMu.Lock()
	saved := resampleKernels
	resampleKernels = make(map[[2]int]resampleKernel)
	resampleKernelsMu.Unlock()
	t.Cleanup(func() {
		resampleKernelsMu.Lock()
		resampleKernels = saved
		resampleKernelsMu.Unlock()
	})

	input := []float32{0.1, -0.2, 0.3, -0.4}
	for i := range maxCachedResampleKernels + 10 {
		from := 16000 + (i+1)*100
		if got, want := resample(input, from, 16000), dsp.Resample(input, from, 16000); !reflect.DeepEqual(got, want) {
			t.Fatalf("resampling differs for %d to 16000", from)
		}
	}
	resampleKernelsMu.RLock()
	cached := len(resampleKernels)
	resampleKernelsMu.RUnlock()
	if cached > maxCachedResampleKernels {
		t.Fatalf("cached kernels = %d, want <= %d", cached, maxCachedResampleKernels)
	}
}
