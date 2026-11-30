package service

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
)

func TestJobsCoalesceCancelAndForce(t *testing.T) {
	m := NewJobManager(1)
	started := make(chan struct{})
	fn := func(ctx context.Context, report func(Stage, int, int)) (JobOutcome, error) {
		close(started)
		report(StageAnalyze, 1, 2)
		<-ctx.Done()
		return JobOutcome{}, ctx.Err()
	}
	h := m.Submit("key", Job{CacheKey: "cache", BankRoot: "bank"}, false, fn)
	if same := m.Submit("key", Job{}, true, nil); same != h {
		t.Fatal("active duplicate was not coalesced")
	}
	<-started
	if !m.Cancel(h.ID) {
		t.Fatal("cancel failed")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if _, err := h.Wait(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("wait: %v", err)
	}
	if j, _ := m.Job(h.ID); j.State != StateCanceled {
		t.Fatalf("state: %+v", j)
	}
	other := m.Submit("key", Job{}, true, func(context.Context, func(Stage, int, int)) (JobOutcome, error) {
		return JobOutcome{CacheKey: "new"}, nil
	})
	if other == h {
		t.Fatal("force did not rebuild")
	}
	if _, err := other.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	if j, _ := m.Job(other.ID); j.State != StateReady || j.CacheKey != "new" {
		t.Fatalf("state: %+v", j)
	}
}

func TestJobIDsUniqueAcrossManagers(t *testing.T) {
	first, second := NewJobManager(), NewJobManager()
	defer first.Close()
	defer second.Close()
	fn := func(context.Context, func(Stage, int, int)) (JobOutcome, error) { return JobOutcome{}, nil }
	a := first.Submit("key", Job{}, false, fn)
	b := second.Submit("key", Job{}, false, fn)
	if a.ID == b.ID {
		t.Fatalf("duplicate job ID %q", a.ID)
	}
	for _, h := range []*JobHandle{a, b} {
		if _, err := h.Wait(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
}

func TestRetryFailedAndCanceledWithoutForce(t *testing.T) {
	m := NewJobManager()
	defer m.Close()
	for _, failure := range []error{fmt.Errorf("failed"), context.Canceled} {
		key := failure.Error()
		old := m.Submit(key, Job{}, false, func(context.Context, func(Stage, int, int)) (JobOutcome, error) {
			return JobOutcome{}, failure
		})
		if _, err := old.Wait(context.Background()); !errors.Is(err, failure) {
			t.Fatalf("first attempt: %v", err)
		}
		retry := m.Submit(key, Job{}, false, func(context.Context, func(Stage, int, int)) (JobOutcome, error) {
			return JobOutcome{}, nil
		})
		if retry == old || retry.ID == old.ID {
			t.Fatal("retry reused the finished job")
		}
		if _, err := retry.Wait(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
}

func TestReplaceJobReleasesIndexAndDropCompactsOrder(t *testing.T) {
	m := NewJobManager()
	defer m.Close()
	idx := &index.Index{}
	first := m.Submit("key", Job{CacheKey: "cache"}, false, func(context.Context, func(Stage, int, int)) (JobOutcome, error) {
		return JobOutcome{Index: idx, CacheKey: "cache"}, nil
	})
	if _, err := first.Wait(context.Background()); err != nil {
		t.Fatal(err)
	}
	second := m.Submit("key", Job{CacheKey: "cache"}, true, func(context.Context, func(Stage, int, int)) (JobOutcome, error) {
		return JobOutcome{}, nil
	})
	if first.outcome.Index != nil {
		t.Fatal("superseded handle retained index")
	}
	if _, err := second.Wait(context.Background()); err != nil {
		t.Fatal(err)
	}
	m.DropByCacheKey("cache")
	if len(m.order) != 0 || len(m.jobs) != 0 {
		t.Fatalf("drop retained order or jobs: %v, %v", m.order, m.jobs)
	}
}

func TestWaiterCancelDoesNotCancelJob(t *testing.T) {
	m := NewJobManager()
	release := make(chan struct{})
	h := m.Submit("key", Job{}, false, func(ctx context.Context, report func(Stage, int, int)) (JobOutcome, error) {
		<-release
		return JobOutcome{}, ctx.Err()
	})
	waitCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := h.Wait(waitCtx); !errors.Is(err, context.Canceled) {
		t.Fatalf("wait: %v", err)
	}
	close(release)
	ctx, stop := context.WithTimeout(context.Background(), time.Second)
	defer stop()
	if _, err := h.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	if j, _ := m.Job(h.ID); j.State != StateReady {
		t.Fatalf("state: %+v", j)
	}
}

func TestRevisionsAndNeedInference(t *testing.T) {
	m := NewJobManager()
	ch, unsubscribe := m.Subscribe()
	defer unsubscribe()
	before := m.Revision()
	need := &encoder.NeedInference{Jobs: []encoder.InferenceJob{{Key: "x"}}}
	h := m.Submit("key", Job{}, false, func(_ context.Context, report func(Stage, int, int)) (JobOutcome, error) {
		report(StageScan, 0, 2)
		report(StageEncode, 2, 2)
		return JobOutcome{}, need
	})
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if rev, err := m.WaitRevision(ctx, before); err != nil || rev <= before {
		t.Fatalf("revision: %d, %v", rev, err)
	}
	if _, err := h.Wait(ctx); !errors.Is(err, need) {
		t.Fatalf("need: %v", err)
	}
	if h.NeedErr != need {
		t.Fatal("need error not retained")
	}
	if j, _ := m.Job(h.ID); j.State != StateFailed || !j.NeedInference || j.Stage != StageEncode || j.Progress != 1 {
		t.Fatalf("state: %+v", j)
	}
	if m.Revision() < before+5 {
		t.Fatalf("too few revisions: %d", m.Revision())
	}
	select {
	case rev := <-ch:
		if rev <= before {
			t.Fatalf("stale tick: %d", rev)
		}
	default:
		t.Fatal("no notification")
	}
	forced := m.Submit("key", Job{}, true, func(context.Context, func(Stage, int, int)) (JobOutcome, error) { return JobOutcome{}, nil })
	if forced == h {
		t.Fatal("failure was not rebuilt")
	}
	if _, err := forced.Wait(ctx); err != nil {
		t.Fatal(err)
	}
}
