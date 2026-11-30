package index

import (
	"math"
	"sync"
)

const (
	maxCachedKernelElements  = 4 << 20
	maxCachedResampleKernels = 32
)

type resampleKernel struct {
	orig, newRate, width, length int
	values                       []float32
}

var (
	resampleKernelsMu sync.RWMutex
	resampleKernels   = make(map[[2]int]resampleKernel)
)

func resample(input []float32, from, to int) []float32 {
	if from <= 0 || to <= 0 || len(input) == 0 {
		return nil
	}
	if from == to {
		return append([]float32(nil), input...)
	}
	kernel := getResampleKernel(from, to)
	outLength := (kernel.newRate*len(input) + kernel.orig - 1) / kernel.orig
	out := make([]float32, outLength)
	for q := range out {
		phase, step := q%kernel.newRate, q/kernel.newRate
		start := step*kernel.orig - kernel.width
		var sum float32
		weights := kernel.values[phase*kernel.length : (phase+1)*kernel.length]
		for tap, weight := range weights {
			at := start + tap
			if at >= 0 && at < len(input) {
				sum += input[at] * weight
			}
		}
		out[q] = sum
	}
	return out
}

func getResampleKernel(from, to int) resampleKernel {
	key := [2]int{from, to}
	resampleKernelsMu.RLock()
	kernel, ok := resampleKernels[key]
	resampleKernelsMu.RUnlock()
	if ok {
		return kernel
	}
	kernel = newResampleKernel(from, to)
	if len(kernel.values) <= maxCachedKernelElements {
		resampleKernelsMu.Lock()
		if _, exists := resampleKernels[key]; !exists && len(resampleKernels) < maxCachedResampleKernels {
			resampleKernels[key] = kernel
		}
		resampleKernelsMu.Unlock()
	}
	return kernel
}

func newResampleKernel(from, to int) resampleKernel {
	a, b := from, to
	for b != 0 {
		a, b = b, a%b
	}
	orig, newRate := from/a, to/a
	base := float32(min(orig, newRate)) * .99
	width := int(math.Ceil(6 * float64(orig) / float64(base)))
	length := 2*width + orig
	kernel := resampleKernel{orig: orig, newRate: newRate, width: width, length: length, values: make([]float32, newRate*length)}
	for phase := 0; phase < newRate; phase++ {
		for tap := 0; tap < length; tap++ {
			idx := float32(tap-width) / float32(orig)
			t := (float32(-phase)/float32(newRate) + idx) * base
			t = max(-6, min(6, t))
			window := float32(math.Cos(float64(t * float32(math.Pi) / 12)))
			window *= window
			t *= float32(math.Pi)
			sinc := float32(1)
			if t != 0 {
				sinc = float32(math.Sin(float64(t))) / t
			}
			kernel.values[phase*length+tap] = sinc * window * (base / float32(orig))
		}
	}
	return kernel
}
