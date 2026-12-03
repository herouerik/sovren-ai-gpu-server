from pathlib import Path
from typing import Dict, List, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class OllamaServiceConfig(BaseSettings):
    name: str
    port: int
    gpu_ids: List[int]
    model: str
    description: str = ""
    systemd_service: str = ""
    # The port LAN clients actually connect to. Usually equals `port`, but on
    # this box `port` is Ollama's real (internal-only) bind and a reverse
    # proxy sits in front on a different public port -- the collectors need
    # both: `port` to query /api/ps directly, `public_port` to watch for the
    # connection pileups a broken caller produces against the real front door.
    public_port: Optional[int] = None
    # Services that are intentionally not running right now (provisioned for
    # a future purpose, never started) shouldn't be reported as "unhealthy"
    # just because nothing answers on their port.
    enabled: bool = True
    # Gateway routing (src/pool_routing.py). `serves`: fnmatch patterns of the
    # model names this service answers; routing is active once any enabled
    # service has some. `pinned`: never switch the resident model.
    # `switch_interval_hours`: this pool's own cooldown between loading a
    # different model (0 = no throttle).
    serves: List[str] = Field(default_factory=list)
    pinned: bool = False
    switch_interval_hours: float = 0
    # Parallel requests the backend serves at once (llama-server -np N); the catalog publishes it so routers can fill free slots.
    slots: int = 1
    # The gateway writes the `requests` rows for this service itself (status,
    # duration, time to first byte) because its backend has no Ollama-style
    # journal to tail (e.g. a llama.cpp server).
    gateway_logs_requests: bool = False
    # Optional fallback completion signal for platforms with no journald
    # (e.g. macOS): path to the reverse proxy's own access log file. Tells
    # you only whether a mirrored prompt's real request eventually finished
    # or failed, not token counts/TTFT (see AccessLogTailer). Unset means
    # this feature is simply off -- nothing tails anything.
    access_log_path: Optional[str] = None

    model_config = SettingsConfigDict(extra="allow")

    def effective_public_port(self) -> int:
        return self.public_port if self.public_port is not None else self.port


class CollectorsConfig(BaseSettings):
    gpu_poll_interval_seconds: int = 2
    gpu_hardware_poll_interval_seconds: int = 60
    ollama_state_poll_interval_seconds: int = 5
    log_poll_interval_seconds: int = 1
    connections_poll_interval_seconds: int = 5
    # Separate, coarser cadence for the durable temperature/power history
    # behind the "GPU Vitals" panel -- recording every gpu_poll_interval_
    # seconds (2s) tick here would be 30x the row count for no benefit on
    # a chart spanning days; this just throttles which already-collected
    # gpu_samples tick gets written to gpu_vitals.
    gpu_vitals_poll_interval_seconds: int = 60

    model_config = SettingsConfigDict(extra="allow")


class StorageConfig(BaseSettings):
    db_path: str = "data/monitor.db"
    # Discrete events (patterns/alerts, load_cycles, benchmark_results):
    # retained for exactly this many calendar days via day-slots that wrap
    # and self-evict on write -- see storage.day_bucket_insert().
    event_retention_days: int = 14
    # Established-connection sample ring: window width and bucket
    # resolution -- see storage.connection_bucket_upsert().
    connection_window_hours: int = 48
    connection_bucket_seconds: int = 30
    # Fixed-capacity ring buffers for raw request/task-sample logs -- see
    # storage.ring_insert(). Sized generously above what any endpoint
    # actually queries (max window is 24h) so it always covers a full day
    # even at high traffic.
    raw_ring_capacity: int = 100_000
    # GPU load samples (util/mem/temp/power) are kept in memory only, never
    # persisted -- this many minutes of history per GPU.
    gpu_sample_memory_minutes: int = 240
    # Durable temperature/power history (the "GPU Vitals" panel) -- its own,
    # longer retention than event_retention_days since this is meant to
    # answer "how hot/power-hungry has this card run over the last N days",
    # not a recent-incidents window.
    gpu_vitals_retention_days: int = 30

    model_config = SettingsConfigDict(extra="allow")


class PatternsConfig(BaseSettings):
    latency_spike_threshold_ms: int = 5000
    swap_spike_multiplier: float = 5.0
    quota_exhaustion_keywords: List[str] = Field(default_factory=lambda: [
        "quota exceeded", "quota exhausted", "rate limit", "rate limited", "too many requests", "429"
    ])
    cpu_spillover_threshold_percent: int = 80
    baseline_window_minutes: int = 10
    reload_storm_count_threshold: int = 5
    reload_storm_window_seconds: int = 300
    ctx_churn_distinct_values_threshold: int = 2
    ctx_churn_window_seconds: int = 900
    near_zero_keep_alive_seconds: int = 5
    connection_pileup_threshold: int = 6
    # A caller whose num_ctx/model mismatch is severe enough gets rejected
    # by Ollama's own fast-reject path (instant 503, no load attempt at
    # all) -- load_cycles-based ctx_churn/model_churn never see this. This
    # threshold/window is deliberately tighter than ctx_churn's (300s vs
    # 900s): a rejected-outright caller retrying every ~90s should trip
    # this well before load_cycles-based detection could ever catch it.
    rejected_model_mismatch_count_threshold: int = 3
    rejected_model_mismatch_window_seconds: int = 300
    # Distinct from the instant, zero-load_cycles-row rejects above: this is
    # a 'starting' -> 'failed' pair that DOES get a load_cycles row, but
    # resolves in seconds rather than the ~90s+ a real cold load on this
    # hardware has ever taken (confirmed repeatedly, e.g. a real 144.99s
    # success and a real 178.2s failure for the unified pool's 79.7B model).
    # A 'failed' row under this threshold was never a real weights-load
    # attempt -- reload_storm/load_cancelled both exclude these so one old
    # mismatched-request source can't paint a healthy pool's alerts red.
    fast_reject_max_duration_seconds: float = 15.0

    model_config = SettingsConfigDict(extra="allow")


class WatchdogConfig(BaseSettings):
    # Off by default -- this is the one feature in this app that takes a
    # real production action (systemctl restart) rather than just
    # observing. A deployer has to opt in deliberately, and needs a
    # sudoers NOPASSWD grant scoped to exactly the restart commands this
    # needs (see README "Watchdog").
    enabled: bool = False
    # A service is "wedged" if real traffic arrived (per prompt_summaries --
    # NOT `requests`, which only records completions and structurally can't
    # see a request that never finishes; see src/watchdog.py module
    # docstring) but llama-server logged zero progress (not even a slow
    # prefill/decode tick) for this whole window. Requires prompt_insight.
    # enabled: true -- without it there's no reliable arrival-time signal
    # and the watchdog stays silent rather than guessing. 1200s (20min) is
    # deliberately well above this fleet's observed cold-load ceiling
    # (~226s) and above any legitimately-slow large-context request (which
    # logs progress every ~10-15s the whole time it's running) -- both of
    # those clear the wedge condition on their own well within this
    # window. Only a genuine hang (confirmed: a GPU PCIe uncorrectable
    # error mid-CUDA-op, see handover doc) sits silent for the full window.
    wedge_window_seconds: int = 1200
    min_real_requests_in_window: int = 1
    # Don't attempt another restart for the same service within this many
    # seconds of the last one -- gives a restart time to actually take
    # effect (cold load + some real traffic) before re-evaluating, and
    # caps the blast radius if restarting doesn't actually fix whatever's
    # wrong.
    restart_cooldown_seconds: int = 1200
    # Hard ceiling regardless of cooldown -- if a service wedges this many
    # times in a rolling 24h, something restarts don't fix is going on
    # (bad hardware, not a transient hang) and this stops trying and
    # raises a pattern for a human instead of restart-looping forever.
    max_restarts_per_day: int = 3

    model_config = SettingsConfigDict(extra="allow")


class PromptInsightConfig(BaseSettings):
    # Off by default: requires a reverse proxy mirroring requests to
    # /api/prompt_mirror (see README "Prompt insight") -- without that
    # nothing ever arrives here regardless of this flag.
    enabled: bool = False
    # Name of an entry in ollama.services to ask for a real ~8-word
    # summary (e.g. an otherwise-idle GPU dedicated to this). Looked up by
    # port only, independent of that service's own `enabled` flag -- not
    # reachable or not configured both just mean every prompt falls back
    # to mechanical truncation, no error.
    summarizer_service: Optional[str] = None
    summarizer_timeout_seconds: float = 20.0
    # The DEFAULT, mechanical, always-on summary shown in the Recent
    # Prompts list row -- stays short on purpose, it's a one-line label.
    fallback_max_words: int = 40
    fallback_max_chars: int = 200
    # The on-demand "Interpret and explain" result (see POST
    # /api/prompt_interpret/{row_id}) is a different use case -- a real
    # explanation someone deliberately asked to read, not a list-row
    # label -- so it gets a much larger budget, both for how much the
    # model is allowed to generate (num_predict) and how much of that
    # output gets kept rather than cut off.
    interpret_num_predict: int = 300
    interpret_max_words: int = 220
    interpret_max_chars: int = 1200
    ring_capacity: int = 100

    model_config = SettingsConfigDict(extra="allow")


class AccessControlConfig(BaseSettings):
    # Enforced only against the blocking gateway (/proxy/ollama/*, see
    # main.py ollama_gateway()) -- /api/prompt_mirror stays passive and
    # can't block anything (mirror subrequests are fire-and-forget).
    # Empty list = no remote caller may request any model at all; a
    # request from 127.0.0.1/::1 is never restricted by this.
    remote_model_allowlist: List[str] = Field(default_factory=list)
    # Models (fnmatch patterns) the gateway answers with 503 for every caller,
    # without touching any pool (a model taken out of service on purpose).
    paused_models: List[str] = Field(default_factory=list)
    # Tier aliases: a name a client may request instead of a model tag, mapped to the services allowed to answer it.
    # The gateway picks the least busy enabled one and rewrites the request's model to that service's own model name.
    tiers: Dict[str, List[str]] = Field(default_factory=dict)

    # Resource-protection throttle, NOT an access-control restriction --
    # applies to every caller (local and remote) alike, since it exists to
    # stop a RAM-constrained box from thrashing between model weights, not
    # to gate who may ask for what. Off by default (false / 0).
    single_model_mode: bool = False
    # Minimum time between loading a DIFFERENT model than whatever is
    # currently tracked as loaded. 0 (with single_model_mode: false) means
    # no throttle at all.
    min_model_switch_interval_hours: float = 0

    # Which ollama.services entry the gateway forwards to and attributes its
    # blocked-request log rows to. The default is the macOS dev setup; on a
    # multi-pool server it MUST be set, or the gateway falls back to port 11435.
    gateway_service: str = "macbook-local"

    model_config = SettingsConfigDict(extra="allow")


class RetentionConfig(BaseSettings):
    # Age limit for anything that can reveal what was asked (see src/retention.py).
    # 0 = off (the default for new installs); set 14 to drop everything older than 14 days.
    max_age_days: float = 0
    # Run inside the monitor every N hours when max_age_days > 0 (the CLI works regardless).
    interval_hours: float = 6
    # Directories whose OLD files are deleted (rotated nginx / Ollama logs, ...). Only regular
    # files directly inside these directories that match log_patterns; no recursion, no symlinks.
    log_dirs: List[str] = Field(default_factory=list)
    log_patterns: List[str] = Field(default_factory=lambda: ["*.log.*", "*.gz", "*.log.[0-9]*"])

    model_config = SettingsConfigDict(extra="allow")


class ServerConfig(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8080
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    model_config = SettingsConfigDict(extra="allow")


def _load_yaml_config() -> dict:
    config_path = Path(__file__).parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


_yaml_config = _load_yaml_config()


class Settings(BaseSettings):
    ollama: dict = Field(default_factory=dict)
    collectors: CollectorsConfig = Field(default_factory=CollectorsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    patterns: PatternsConfig = Field(default_factory=PatternsConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    prompt_insight: PromptInsightConfig = Field(default_factory=PromptInsightConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    access_control: AccessControlConfig = Field(default_factory=AccessControlConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)

    model_config = SettingsConfigDict(extra="allow")

    def __init__(self, **kwargs):
        # Merge YAML config with any provided kwargs
        merged = {**_yaml_config, **kwargs}
        super().__init__(**merged)

    def get_ollama_services(self) -> List[OllamaServiceConfig]:
        services = self.ollama.get("services", [])
        return [OllamaServiceConfig(**s) for s in services]

    def get_ollama_service(self, name: str) -> Optional[OllamaServiceConfig]:
        return next((s for s in self.get_ollama_services() if s.name == name), None)


settings = Settings()