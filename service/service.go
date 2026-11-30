package service

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"sync"

	"github.com/yh2237/UtauIDX/encoder"
	"github.com/yh2237/UtauIDX/index"
	"github.com/yh2237/UtauIDX/speechpool"
)

type Config struct {
	CacheDir         string
	World            index.World
	Renderer         speechpool.PhraseRenderer
	Encoders         *encoder.Registry
	PoolMode         speechpool.PoolMode
	ReversedPool     *bool
	SineC35Threshold float64
	MaxBuilds        int
	DisablePartCache bool
	CleanupPolicy    CleanupPolicy
}

type Service struct {
	cfg           Config
	jobs          *JobManager
	indexMu       sync.Mutex
	indexes       map[string]*index.Index
	queryMu       sync.Mutex
	queries       []queryCacheEntry
	cleanupOnce   sync.Once
	cleanupResult CleanupResult
	cleanupErr    error
	babbleMu      sync.Mutex
	foreground    sync.RWMutex
}

func New(cfg Config) (*Service, error) {
	if cfg.World == nil {
		return nil, errors.New("service: WORLD is required")
	}
	if cfg.Encoders == nil || len(cfg.Encoders.List()) == 0 {
		return nil, errors.New("service: at least one encoder is required")
	}
	if cfg.PoolMode == "" {
		cfg.PoolMode = speechpool.PoolAuto
	}
	if cfg.ReversedPool == nil {
		yes := true
		cfg.ReversedPool = &yes
	}
	if cfg.SineC35Threshold <= 0 {
		cfg.SineC35Threshold = 1.25
	}
	if cfg.MaxBuilds <= 0 {
		cfg.MaxBuilds = 1
	}
	return &Service{cfg: cfg, jobs: NewJobManager(cfg.MaxBuilds), indexes: make(map[string]*index.Index)}, nil
}

func (s *Service) Close() error      { s.jobs.Close(); return nil }
func (s *Service) Jobs() *JobManager { return s.jobs }

func (s *Service) Snapshot() Snapshot {
	indexes := []IndexInfo{}
	if s.cfg.CacheDir != "" {
		indexes, _ = ListIndexes(s.cfg.CacheDir)
	}
	if indexes == nil {
		indexes = []IndexInfo{}
	}
	return Snapshot{Revision: s.jobs.Revision(), Device: encoder.LastDevice(), Jobs: s.jobs.Jobs(), Indexes: indexes}
}

func (s *Service) Prepare(spec IndexSpec) Job {
	h := s.submit(spec, false)
	j, ok := s.jobs.Job(h.ID)
	if !ok {
		return Job{ID: h.ID, State: StateCanceled, Error: context.Canceled.Error()}
	}
	return j
}

func (s *Service) EnsureIndex(ctx context.Context, spec IndexSpec, force bool, logf func(string)) (*index.Index, error) {
	h := s.submit(spec, force)
	out, err := h.Wait(ctx)
	if logf != nil {
		for _, line := range out.Logs {
			logf(line)
		}
	}
	return out.Index, err
}

func (s *Service) submit(spec IndexSpec, force bool) *JobHandle {
	mode := spec.PoolMode
	if mode == "" {
		mode = s.cfg.PoolMode
	}
	reversed := *s.cfg.ReversedPool
	if spec.Reversed != nil {
		reversed = *spec.Reversed
	}
	key := jobKey(spec, mode, reversed)
	initial := Job{BankRoot: spec.BankRoot, Voicebank: filepath.Base(spec.BankRoot), Color: spec.Color, Tone: spec.Tone, PoolMode: mode, Reversed: reversed}
	files := append([]speechpool.Entry(nil), spec.Entries...)
	scanned, profile, scanErr := speechpool.ScanRawVoicebank(spec.BankRoot)
	if len(files) == 0 {
		files = scanned
	}
	source, sourceErr := sourceKey(files)
	if len(files) > 0 {
		if sourceErr == nil {
			initial.CacheKey = cacheKey(spec, source, s.cfg.Encoders.List(), mode, reversed)
			key += "|" + initial.CacheKey
		}
	}
	return s.jobs.SubmitWithProgress(key, initial, force, func(ctx context.Context, report func(Stage, int, int, float64)) (JobOutcome, error) {
		return s.build(ctx, spec, force, mode, reversed, buildSource{files, profile, scanErr, source, sourceErr}, report)
	})
}

func (s *Service) DeleteIndex(name string) (bool, error) {
	if err := ValidateIndexName(name); err != nil {
		return false, err
	}
	key := strings.TrimSuffix(name, filepath.Ext(name))
	for _, h := range s.jobs.cancelByCacheKey(key) {
		<-h.done
	}
	s.jobs.DropByCacheKey(key)
	s.indexMu.Lock()
	delete(s.indexes, key)
	s.indexMu.Unlock()
	if s.cfg.CacheDir == "" {
		return false, nil
	}
	return RemoveIndexFile(s.cfg.CacheDir, name)
}

func (s *Service) Cleanup() (CleanupResult, error) {
	s.cleanupOnce.Do(func() { s.cleanupResult, s.cleanupErr = Cleanup(s.cfg.CacheDir, s.cfg.CleanupPolicy) })
	return s.cleanupResult, s.cleanupErr
}
