package service

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/speechpool"
)

var globalJobSeq atomic.Uint64

type JobOutcome struct {
	Index        *index.Index
	ResolvedMode speechpool.PoolMode
	Reversed     bool
	C35          float64
	CacheKey     string
	FromCache    bool
	Logs         []string
}

type JobHandle struct {
	ID         string
	NeedErr    *encoder.NeedInference
	manager    *JobManager
	done       chan struct{}
	ctx        context.Context
	cancel     context.CancelFunc
	outcome    JobOutcome
	err        error
	lastNotify time.Time
}

func (h *JobHandle) Wait(ctx context.Context) (JobOutcome, error) {
	select {
	case <-ctx.Done():
		return JobOutcome{}, ctx.Err()
	case <-h.done:
	}
	h.manager.mu.Lock()
	defer h.manager.mu.Unlock()
	out := h.outcome
	out.Logs = append([]string(nil), out.Logs...)
	return out, h.err
}

type JobManager struct {
	mu       sync.Mutex
	sem      chan struct{}
	jobs     map[string]Job
	handles  map[string]*JobHandle
	byKey    map[string]string
	order    []string
	revision uint64
	closed   bool
	wg       sync.WaitGroup
	subs     map[chan uint64]struct{}
}

func NewJobManager(maxBuilds ...int) *JobManager {
	n := 1
	if len(maxBuilds) > 0 && maxBuilds[0] > 0 {
		n = maxBuilds[0]
	}
	return &JobManager{sem: make(chan struct{}, n), jobs: make(map[string]Job), handles: make(map[string]*JobHandle), byKey: make(map[string]string), subs: make(map[chan uint64]struct{})}
}

func (m *JobManager) initLocked() {
	if m.sem == nil {
		m.sem = make(chan struct{}, 1)
	}
	if m.jobs == nil {
		m.jobs = make(map[string]Job)
	}
	if m.handles == nil {
		m.handles = make(map[string]*JobHandle)
	}
	if m.byKey == nil {
		m.byKey = make(map[string]string)
	}
	if m.subs == nil {
		m.subs = make(map[chan uint64]struct{})
	}
}

func (m *JobManager) bumpLocked() {
	m.revision++
	for ch := range m.subs {
		select {
		case ch <- m.revision:
		default:
			select {
			case <-ch:
			default:
			}
			select {
			case ch <- m.revision:
			default:
			}
		}
	}
}

func (m *JobManager) Submit(key string, initial Job, force bool, fn func(context.Context, func(Stage, int, int)) (JobOutcome, error)) *JobHandle {
	return m.SubmitWithProgress(key, initial, force, func(ctx context.Context, report func(Stage, int, int, float64)) (JobOutcome, error) {
		if fn == nil {
			return JobOutcome{}, fmt.Errorf("nil job function")
		}
		return fn(ctx, func(stage Stage, done, total int) { report(stage, done, total, -1) })
	})
}

func (m *JobManager) SubmitWithProgress(key string, initial Job, force bool, fn func(context.Context, func(Stage, int, int, float64)) (JobOutcome, error)) *JobHandle {
	m.mu.Lock()
	m.initLocked()
	if m.closed {
		id := fmt.Sprintf("job-%d", globalJobSeq.Add(1))
		h := &JobHandle{ID: id, manager: m, done: make(chan struct{}), err: context.Canceled}
		close(h.done)
		m.mu.Unlock()
		return h
	}
	if id, ok := m.byKey[key]; ok {
		if h := m.handles[id]; h != nil {
			state := m.jobs[id].State
			if state == StateQueued || state == StateBuilding || (!force && state == StateReady) {
				m.mu.Unlock()
				return h
			}
			select {
			case <-h.done:
				h.outcome.Index = nil
			default:
			}
		}
	}
	id := fmt.Sprintf("job-%d", globalJobSeq.Add(1))
	ctx, cancel := context.WithCancel(context.Background())
	h := &JobHandle{ID: id, manager: m, done: make(chan struct{}), ctx: ctx, cancel: cancel}
	initial.ID, initial.State, initial.Stage = id, StateQueued, ""
	initial.Done, initial.Total, initial.Progress = 0, 0, 0
	initial.Error, initial.NeedInference = "", false
	initial.QueuedAtUnix, initial.StartedAtUnix, initial.FinishedAtUnix = time.Now().Unix(), 0, 0
	m.jobs[id], m.handles[id], m.byKey[key] = initial, h, id
	m.order = append(m.order, id)
	m.bumpLocked()
	m.wg.Add(1)
	m.mu.Unlock()
	go m.run(h, fn)
	return h
}

func (m *JobManager) run(h *JobHandle, fn func(context.Context, func(Stage, int, int, float64)) (JobOutcome, error)) {
	defer m.wg.Done()
	select {
	case m.sem <- struct{}{}:
		defer func() { <-m.sem }()
	case <-h.ctx.Done():
		m.finish(h, JobOutcome{}, h.ctx.Err())
		return
	}
	if err := h.ctx.Err(); err != nil {
		m.finish(h, JobOutcome{}, err)
		return
	}
	m.mu.Lock()
	j := m.jobs[h.ID]
	j.State, j.StartedAtUnix = StateBuilding, time.Now().Unix()
	m.jobs[h.ID] = j
	m.bumpLocked()
	m.mu.Unlock()
	report := func(stage Stage, done, total int, overall float64) {
		m.mu.Lock()
		defer m.mu.Unlock()
		j := m.jobs[h.ID]
		if j.State != StateBuilding {
			return
		}
		changed := stage != j.Stage
		j.Stage, j.Done, j.Total = stage, max(0, done), max(0, total)
		if overall < 0 && j.Total > 0 {
			overall = float64(min(j.Done, j.Total)) / float64(j.Total)
		}
		if overall >= 0 {
			j.Progress = max(j.Progress, min(1, overall))
		}
		m.jobs[h.ID] = j
		now := time.Now()
		if changed || now.Sub(h.lastNotify) >= 50*time.Millisecond || (j.Total > 0 && j.Done >= j.Total) {
			h.lastNotify = now
			m.bumpLocked()
		}
	}
	if fn == nil {
		m.finish(h, JobOutcome{}, fmt.Errorf("nil job function"))
		return
	}
	out, err := fn(h.ctx, report)
	if h.ctx.Err() != nil {
		err = h.ctx.Err()
	}
	m.finish(h, out, err)
}

func (m *JobManager) finish(h *JobHandle, out JobOutcome, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	j, retained := m.jobs[h.ID]
	if !retained {
		h.outcome, h.err = out, err
		close(h.done)
		return
	}
	j.FinishedAtUnix = time.Now().Unix()
	if out.CacheKey != "" {
		j.CacheKey = out.CacheKey
	}
	j.ResolvedMode, j.Reversed, j.C35 = out.ResolvedMode, out.Reversed, out.C35
	if err == nil {
		j.State = StateReady
		j.Progress = 1
	} else {
		j.Error = err.Error()
		if errors.Is(err, context.Canceled) {
			j.State = StateCanceled
		} else {
			j.State = StateFailed
		}
		var need *encoder.NeedInference
		if errors.As(err, &need) {
			j.NeedInference, h.NeedErr = true, need
		}
	}
	m.jobs[h.ID], h.outcome, h.err = j, out, err
	m.bumpLocked()
	close(h.done)
}

func (m *JobManager) Cancel(id string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	h := m.handles[id]
	if h == nil {
		return false
	}
	s := m.jobs[id].State
	if s != StateQueued && s != StateBuilding {
		return false
	}
	h.cancel()
	return true
}

func (m *JobManager) CancelByCacheKey(cacheKey string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	changed := false
	for id, j := range m.jobs {
		if j.CacheKey == cacheKey && (j.State == StateQueued || j.State == StateBuilding) {
			m.handles[id].cancel()
			changed = true
		}
	}
	return changed
}

func (m *JobManager) CancelAll() {
	m.mu.Lock()
	defer m.mu.Unlock()
	for id, j := range m.jobs {
		if j.State == StateQueued || j.State == StateBuilding {
			m.handles[id].cancel()
		}
	}
}

func (m *JobManager) Close() {
	m.mu.Lock()
	m.closed = true
	for id, j := range m.jobs {
		if j.State == StateQueued || j.State == StateBuilding {
			m.handles[id].cancel()
		}
	}
	m.mu.Unlock()
	m.wg.Wait()
}

func (m *JobManager) cancelByCacheKey(cacheKey string) []*JobHandle {
	m.mu.Lock()
	defer m.mu.Unlock()
	var active []*JobHandle
	for id, j := range m.jobs {
		if j.CacheKey == cacheKey && (j.State == StateQueued || j.State == StateBuilding) {
			h := m.handles[id]
			h.cancel()
			active = append(active, h)
		}
	}
	return active
}

func (m *JobManager) Jobs() []Job {
	m.mu.Lock()
	defer m.mu.Unlock()
	result := make([]Job, 0, len(m.jobs))
	for _, id := range m.order {
		if j, ok := m.jobs[id]; ok {
			result = append(result, j)
		}
	}
	return result
}

func (m *JobManager) Job(id string) (Job, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	j, ok := m.jobs[id]
	return j, ok
}

func (m *JobManager) Revision() uint64 { m.mu.Lock(); defer m.mu.Unlock(); return m.revision }

func (m *JobManager) Subscribe() (<-chan uint64, func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.initLocked()
	ch := make(chan uint64, 1)
	m.subs[ch] = struct{}{}
	return ch, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		if _, ok := m.subs[ch]; ok {
			delete(m.subs, ch)
			close(ch)
		}
	}
}

func (m *JobManager) WaitRevision(ctx context.Context, after uint64) (uint64, error) {
	ch, unsubscribe := m.Subscribe()
	defer unsubscribe()
	if rev := m.Revision(); rev > after {
		return rev, nil
	}
	for {
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case rev, ok := <-ch:
			if !ok {
				return 0, context.Canceled
			}
			if rev > after {
				return rev, nil
			}
		}
	}
}

func (m *JobManager) DropByCacheKey(cacheKey string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	changed := false
	for id, j := range m.jobs {
		if j.CacheKey != cacheKey {
			continue
		}
		if j.State == StateQueued || j.State == StateBuilding {
			m.handles[id].cancel()
		}
		delete(m.jobs, id)
		delete(m.handles, id)
		changed = true
	}
	for key, id := range m.byKey {
		if _, exists := m.jobs[id]; !exists {
			delete(m.byKey, key)
		}
	}
	if changed {
		order := m.order[:0]
		for _, id := range m.order {
			if _, exists := m.jobs[id]; exists {
				order = append(order, id)
			}
		}
		m.order = order
		m.bumpLocked()
	}
}
