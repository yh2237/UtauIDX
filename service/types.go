package service

import "github.com/yh2237/UtauIDX/speechpool"

type State string

const (
	StateMissing  State = "missing"
	StateQueued   State = "queued"
	StateBuilding State = "building"
	StateReady    State = "ready"
	StateFailed   State = "failed"
	StateCanceled State = "canceled"
	StateStale    State = "stale"
)

type Stage string

const (
	StageScan     Stage = "scan"
	StageAnalyze  Stage = "analyze"
	StageClassify Stage = "classify"
	StageBabble   Stage = "babble"
	StageEncode   Stage = "encode"
	StageWrite    Stage = "write"
)

type IndexSpec struct {
	BankRoot string
	Color    string
	Tone     string
	Entries  []speechpool.Entry
	PoolMode speechpool.PoolMode
	Reversed *bool
}

type Job struct {
	ID             string              `json:"id"`
	CacheKey       string              `json:"cache_key,omitempty"`
	BankRoot       string              `json:"bank_root"`
	Voicebank      string              `json:"voicebank"`
	Color          string              `json:"color,omitempty"`
	Tone           string              `json:"tone,omitempty"`
	PoolMode       speechpool.PoolMode `json:"pool_mode,omitempty"`
	ResolvedMode   speechpool.PoolMode `json:"resolved_mode,omitempty"`
	Reversed       bool                `json:"reversed,omitempty"`
	State          State               `json:"state"`
	Stage          Stage               `json:"stage,omitempty"`
	Done           int                 `json:"done,omitempty"`
	Total          int                 `json:"total,omitempty"`
	Progress       float64             `json:"progress,omitempty"`
	C35            float64             `json:"c35,omitempty"`
	Error          string              `json:"error,omitempty"`
	NeedInference  bool                `json:"need_inference,omitempty"`
	QueuedAtUnix   int64               `json:"queued_at_unix,omitempty"`
	StartedAtUnix  int64               `json:"started_at_unix,omitempty"`
	FinishedAtUnix int64               `json:"finished_at_unix,omitempty"`
}

type IndexInfo struct {
	Name            string  `json:"name"`
	Path            string  `json:"path"`
	Voicebank       string  `json:"voicebank"`
	Source          string  `json:"source,omitempty"`
	CacheKey        string  `json:"cache_key,omitempty"`
	Color           string  `json:"color,omitempty"`
	Tone            string  `json:"tone,omitempty"`
	PoolMode        string  `json:"pool_mode,omitempty"`
	Reversed        bool    `json:"reversed,omitempty"`
	C35             float64 `json:"c35,omitempty"`
	Frames          int     `json:"frames,omitempty"`
	Files           int     `json:"files,omitempty"`
	Model           string  `json:"model"`
	Version         int     `json:"version"`
	SizeBytes       int64   `json:"size_bytes"`
	ModifiedMS      int64   `json:"modified_ms"`
	CreatedAtUnix   int64   `json:"created_at_unix,omitempty"`
	BuildDurationMS int64   `json:"build_duration_ms,omitempty"`
	Stale           bool    `json:"stale,omitempty"`
	StaleReason     string  `json:"stale_reason,omitempty"`
}

type Snapshot struct {
	Revision uint64      `json:"revision"`
	Device   string      `json:"device,omitempty"`
	Jobs     []Job       `json:"jobs"`
	Indexes  []IndexInfo `json:"indexes"`
}
