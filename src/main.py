from __future__ import annotations

import sys
from pathlib import Path


def _verify_running_from_project_venv() -> None:
    """Fail loudly, immediately, before any real import happens -- rather
    than the confusing `TypeError: unhashable type: 'dict'` a mismatched
    global jinja2 produces deep inside template rendering on the first
    request. A bare `uvicorn src.main:app` resolves to whatever `uvicorn`
    is first on PATH (often `~/.local/bin/uvicorn`), which runs against
    globally-installed packages instead of this project's pinned
    `requirements.txt` versions -- `run.sh` exists specifically to avoid
    this, but nothing stopped someone from bypassing it. Confirmed live:
    global jinja2 3.1.2 has this exact caching bug, the pinned 3.1.4 does
    not.
    """
    project_root = Path(__file__).resolve().parent.parent
    venv_dir = project_root / ".venv"
    if not venv_dir.exists():
        return  # no .venv at all yet (e.g. fresh checkout, first-time setup) -- let pip/venv errors surface normally
    # sys.prefix (not sys.executable) is the correct check here: a venv's
    # bin/python is typically a symlink to the base interpreter it was
    # created from, so resolving sys.executable follows that symlink right
    # back out of .venv even when correctly invoked through it. sys.prefix
    # reflects the active environment regardless of that symlink.
    if Path(sys.prefix).resolve() != venv_dir.resolve():
        sys.stderr.write(
            "\n"
            "=========================================================================\n"
            "  sovren-ai-gpu-server: not running from this project's .venv\n"
            "-------------------------------------------------------------------------\n"
            f"  Running interpreter : {sys.executable}\n"
            f"  Expected under      : {venv_dir}\n"
            "\n"
            "  A bare `uvicorn src.main:app` (or a global `python`) resolves to\n"
            "  whatever's first on PATH, which runs against globally-installed\n"
            "  packages instead of this project's pinned requirements.txt versions.\n"
            "  This has previously caused a silent `TypeError: unhashable type:\n"
            "  'dict'` from a mismatched global jinja2 on the very first request.\n"
            "\n"
            "  Run it via the wrapper instead:\n"
            "      ./run.sh\n"
            "  or invoke uvicorn through the venv's own interpreter explicitly:\n"
            "      .venv/bin/python -m uvicorn src.main:app --reload --host 0.0.0.0 --port 8082\n"
            "=========================================================================\n\n"
        )
        sys.exit(1)


_verify_running_from_project_venv()

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import httpx

from src.config import settings
from src.storage import (
    get_db, execute, query_all, query_one, ring_insert, upgrade_ring_row,
    attach_prompt_metrics, attach_prompt_status, cache_raw_prompt, get_raw_prompt,
    latest_gpu_samples, query_gpu_samples, resident_model, record_progress,
    day_bucket_insert,
)
from src.collectors import GPUCollector, OllamaStateCollector, LogTailer, AccessLogTailer, ConnectionsCollector, GPUHardwareCollector
from src.lifecycle import get_tracker
from src.patterns import analyze_and_store
from src.watchdog import check_and_remediate_wedged_services
from src import pool_routing

# Global state
gpu_collector: GPUCollector = GPUCollector()
ollama_state_collector: OllamaStateCollector = OllamaStateCollector()
log_tailer: LogTailer = LogTailer()
access_log_tailer: AccessLogTailer = AccessLogTailer()
connections_collector: ConnectionsCollector = ConnectionsCollector()
gpu_hardware_collector: GPUHardwareCollector = GPUHardwareCollector()
ws_connections: List[WebSocket] = []
STARTED_AT: float = time.time()
# Guards the prompt-summarizer against exactly the kind of overload it can
# itself cause -- OLLAMA_NUM_PARALLEL=1 on every summarizer service
# configured so far means it can only truly work on one call at a time. A
# burst of mirrored prompts fires one independent asyncio.create_task per
# prompt; queueing the rest behind a semaphore just delays the pileup
# instead of fixing it (each waiting task still holds real memory/asyncio
# state, and by the time its turn comes the summary may be pointless).
# Instead: if the summarizer is already busy, skip immediately and leave
# the mechanical-truncation fallback in place -- never queue. Plain bool,
# not a lock/semaphore: single-threaded asyncio event loop, no `await`
# between the check and the set, so there's no race to guard against.
SUMMARIZER_BUSY = False


async def broadcast_ws(message: Dict[str, Any]):
    """Broadcast message to all connected WebSocket clients."""
    dead = []
    for ws in ws_connections:
        try:
            await ws.send_json(message)
        except:
            dead.append(ws)
    for ws in dead:
        ws_connections.remove(ws)


async def collector_orchestrator():
    """Background task that runs all collectors and pattern analysis."""
    last_gpu_hw = 0.0
    last_gpu_vitals = 0.0
    last_wal_checkpoint = 0.0
    wal_checkpoint_interval_seconds = 60
    tracker = get_tracker()
    while True:
        try:
            # GPU samples
            gpu_samples = await gpu_collector.collect()
            await gpu_collector.store_samples(gpu_samples)
            await broadcast_ws({"type": "gpu_update", "data": [s.__dict__ for s in gpu_samples]})

            # GPU Vitals: durable temp/power history, far coarser than the
            # ~2s in-memory gpu_samples tick above -- see gpu_vitals table
            # comment and settings.collectors.gpu_vitals_poll_interval_seconds.
            now_vitals = time.time()
            if gpu_samples and now_vitals - last_gpu_vitals > settings.collectors.gpu_vitals_poll_interval_seconds:
                for s in gpu_samples:
                    day_bucket_insert("gpu_vitals", {
                        "timestamp": s.timestamp, "gpu_index": s.gpu_index, "name": s.name,
                        "temperature_c": s.temperature_c, "power_watts": s.power_watts,
                        "power_limit_watts": s.power_limit_watts,
                    }, timestamp=s.timestamp, retention_days=settings.storage.gpu_vitals_retention_days)
                last_gpu_vitals = now_vitals

            # Ollama state — also feeds the lifecycle tracker (eviction
            # detection, keep_alive_expires_at capture)
            ollama_states = await ollama_state_collector.collect()
            await ollama_state_collector.store_states(ollama_states)
            for state in ollama_states:
                await tracker.handle_ollama_state(state.service_name, state.models)

            # Connections — the signal that caught the real pileup incident
            conn_samples = await connections_collector.collect()
            await connections_collector.store_samples(conn_samples)
            if conn_samples:
                await broadcast_ws({"type": "connections_update", "data": conn_samples})

            # GPU hardware health — slow cadence, rarely changes
            now = time.time()
            if now - last_gpu_hw > settings.collectors.gpu_hardware_poll_interval_seconds:
                hw_samples = await gpu_hardware_collector.collect()
                await gpu_hardware_collector.store_samples(hw_samples)
                last_gpu_hw = now

            # Pattern analysis
            patterns = await analyze_and_store()
            if patterns:
                await broadcast_ws({"type": "patterns", "data": [
                    {"timestamp": p.timestamp, "type": p.pattern_type,
                     "severity": p.severity, "description": p.description}
                    for p in patterns
                ]})

            # WAL checkpoint: independent of row retention -- under
            # continuous concurrent reads (API GETs), SQLite's automatic
            # checkpoint can starve indefinitely and let the WAL journal
            # file itself grow unboundedly even though every table is now
            # bounded. TRUNCATE checkpoints then truncates it back to zero.
            if now - last_wal_checkpoint > wal_checkpoint_interval_seconds:
                get_db().execute("PRAGMA wal_checkpoint(TRUNCATE)")
                last_wal_checkpoint = now

        except Exception as e:
            print(f"Collector error: {e}")

        await asyncio.sleep(settings.collectors.gpu_poll_interval_seconds)


_INFERENCE_ENDPOINT_SUFFIXES = ("/api/generate", "/api/chat", "/v1/chat/completions")


async def log_capture_orchestrator():
    """Captures ollama logs: access-log requests, load-cycle lifecycle
    events, and per-task slot timing, from the same journald tail. Also
    tails each service's own reverse-proxy access log file, if configured
    (`access_log_path`) -- the only completion signal available at all on a
    platform with no journald (see AccessLogTailer)."""
    tracker = get_tracker()
    # entry.service_name is the actual systemd unit; map it back to the
    # config's public_port for lifecycle connection snapshots.
    service_lookup = {
        (svc.systemd_service or f"ollama-{svc.name}.service"): svc
        for svc in settings.get_ollama_services()
    }
    access_log_services = [svc for svc in settings.get_ollama_services() if svc.access_log_path]
    while True:
        try:
            for svc in access_log_services:
                if not svc.enabled:
                    continue
                entries = await access_log_tailer.tail_new_lines(svc.access_log_path)
                for entry in entries:
                    if entry.method != "POST" or not entry.path.rstrip("/").endswith(_INFERENCE_ENDPOINT_SUFFIXES):
                        continue
                    if entry.status == 403:
                        # ollama_gateway() (main.py) already logged this one
                        # directly, with the real parsed model, at the moment it
                        # refused the request -- it never reached Ollama, so there
                        # is no pending prompt_summaries row to correlate this
                        # access-log line against. Calling attach_prompt_status
                        # here would just misattribute it to whatever unrelated
                        # local prompt happened to be pending nearest in time.
                        continue
                    status = "completed" if 200 <= entry.status < 400 else "failed"
                    attach_prompt_status(svc.name, entry.timestamp, status, status_detail=f"HTTP {entry.status}")

            for systemd_name, svc in service_lookup.items():
                if not svc.enabled:
                    continue
                entries = await log_tailer.tail_service(systemd_name)
                for entry in entries:
                    # Every extractor below tags events with `entry.service_name`,
                    # which is the raw systemd unit ("ollama-unified.service").
                    # Everywhere else (connection_samples, health_status
                    # queries) keys off the friendly config name
                    # ("gpu-unified") instead -- normalize to that here, once,
                    # rather than have two service-name conventions that
                    # silently never join.
                    if log_tailer.is_progress_line(entry):
                        record_progress(svc.name, entry.timestamp)

                    req_info = log_tailer.extract_request_info(entry)
                    if req_info:
                        req_info["service_name"] = svc.name
                        ring_insert("requests", {
                            "timestamp": req_info["timestamp"],
                            "service_name": req_info["service_name"],
                            "endpoint": req_info["path"],
                            "method": req_info["method"],
                            "client_ip": req_info["client_ip"],
                            "status_code": req_info["status_code"],
                            "duration_ms": req_info["duration_ms"],
                            "error": req_info["error"],
                        }, capacity=settings.storage.raw_ring_capacity)
                        await broadcast_ws({"type": "request", "data": req_info})
                        continue  # a line is one of these three kinds, never more than one

                    lifecycle_event = log_tailer.extract_lifecycle_event(entry)
                    if lifecycle_event:
                        lifecycle_event["service_name"] = svc.name
                        await tracker.handle_event(lifecycle_event, public_port=svc.effective_public_port())
                        await broadcast_ws({"type": "lifecycle_event", "data": lifecycle_event})
                        continue

                    slot_info = log_tailer.extract_slot_info(entry)
                    if slot_info:
                        slot_info["service_name"] = svc.name
                        ring_insert("task_samples", {
                            "timestamp": slot_info["timestamp"],
                            "service_name": slot_info["service_name"],
                            "task_id": slot_info["task_id"],
                            "total_tokens": slot_info["total_tokens"],
                            "ttft_ms": slot_info["ttft_ms"],
                            "prefill_tps": slot_info["prefill_tps"],
                            "decode_tps": slot_info["decode_tps"],
                        }, capacity=settings.storage.raw_ring_capacity)
                        # Best-effort: attach these same numbers to the
                        # Recent Prompts row this task most likely came
                        # from -- see storage.attach_prompt_metrics(). Skip
                        # entirely if ttft_ms is missing (e.g. an errored/
                        # cancelled task with no timing lines) -- writing
                        # nulls would leave the row matchable as "still
                        # pending" and risk a later task attaching to it
                        # instead of its own.
                        if slot_info["ttft_ms"] is not None:
                            attach_prompt_metrics(slot_info["service_name"], slot_info["timestamp"], {
                                "total_tokens": slot_info["total_tokens"],
                                "ttft_ms": slot_info["ttft_ms"],
                                "prefill_tps": slot_info["prefill_tps"],
                                "decode_tps": slot_info["decode_tps"],
                            })
                        await broadcast_ws({"type": "slot_release", "data": slot_info})
        except Exception as e:
            print(f"Log capture error: {e}")
        await asyncio.sleep(settings.collectors.log_poll_interval_seconds)


# Independent of collector_orchestrator's cadence (which drives fast-moving
# GPU/connection samples) -- a wedge, by definition, can't be judged any
# faster than settings.watchdog.wedge_window_seconds allows anyway, so this
# runs on its own fixed 60s tick rather than borrowing gpu_poll_interval_seconds.
_WATCHDOG_POLL_SECONDS = 60


async def watchdog_orchestrator():
    """No-op every tick when settings.watchdog.enabled is false (the
    default) -- see src/watchdog.py for what this actually checks."""
    while True:
        try:
            patterns = await check_and_remediate_wedged_services()
            if patterns:
                await broadcast_ws({"type": "patterns", "data": [
                    {"timestamp": p.timestamp, "type": p.pattern_type,
                     "severity": p.severity, "description": p.description}
                    for p in patterns
                ]})
        except Exception as e:
            print(f"Watchdog error: {e}")
        await asyncio.sleep(_WATCHDOG_POLL_SECONDS)


async def retention_orchestrator():
    """Apply the age limit (src/retention.py) every retention.interval_hours; does nothing when max_age_days is 0."""
    from src import retention
    while True:
        if settings.retention.max_age_days > 0:
            try:
                res = await asyncio.to_thread(retention.run_once, settings)
                print(f"Retention: rows {res.get('rows')}, files removed {len(res.get('files', []))}")
            except Exception as e:  # never let cleanup take the monitor down
                print(f"Retention error: {e}")
        await asyncio.sleep(max(settings.retention.interval_hours, 0.1) * 3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("Starting sovren-ai-gpu-server...")
    collector_task = asyncio.create_task(collector_orchestrator())
    log_task = asyncio.create_task(log_capture_orchestrator())
    watchdog_task = asyncio.create_task(watchdog_orchestrator())
    retention_task = asyncio.create_task(retention_orchestrator())
    try:
        yield
    finally:
        # Shutdown
        print("Shutting down...")
        collector_task.cancel()
        log_task.cancel()
        watchdog_task.cancel()
        retention_task.cancel()
        try:
            await collector_task
        except asyncio.CancelledError:
            pass
        try:
            await log_task
        except asyncio.CancelledError:
            pass
        try:
            await watchdog_task
        except asyncio.CancelledError:
            pass
        try:
            await retention_task
        except asyncio.CancelledError:
            pass
        gpu_collector.cleanup()
        await ollama_state_collector.close()


app = FastAPI(
    title="sovren-ai-gpu-server",
    description="GPU Ollama Traffic Monitor",
    version="0.1.0",
    lifespan=lifespan
)

# Static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# =============================================================================
# API ROUTES
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.get("/api/requests")
async def get_requests(
    limit: int = Query(100, le=1000),
    offset: int = Query(0, ge=0),
    service: Optional[str] = None,
    model: Optional[str] = None,
    endpoint: Optional[str] = None,
    client_ip: Optional[str] = None,
    since: Optional[float] = None,
    has_error: Optional[bool] = None
):
    """Get paginated request log with filters."""
    conditions = []
    params = []

    if service:
        conditions.append("service_name = ?")
        params.append(service)
    if model:
        conditions.append("model = ?")
        params.append(model)
    if endpoint:
        conditions.append("endpoint = ?")
        params.append(endpoint)
    if client_ip:
        conditions.append("client_ip = ?")
        params.append(client_ip)
    if since:
        conditions.append("timestamp > ?")
        params.append(since)
    if has_error is not None:
        conditions.append("error IS NOT NULL" if has_error else "error IS NULL")

    where = "WHERE " + " AND ".join(conditions) if conditions else ""

    total = query_one(f"SELECT COUNT(*) as c FROM requests {where}", tuple(params))["c"]

    rows = execute(f"""
        SELECT * FROM requests
        {where}
        ORDER BY timestamp DESC
        LIMIT ? OFFSET ?
    """, tuple(params + [limit, offset])).fetchall()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "requests": [dict(r) for r in rows]
    }


@app.get("/api/metrics/summary")
async def get_metrics_summary(
    window_seconds: int = Query(300, ge=60, le=86400)
):
    """Aggregated metrics by model, service, GPU."""
    cutoff = time.time() - window_seconds

    # By model (fallback to service_name when model is null)
    by_model = [dict(r) for r in execute("""
        SELECT COALESCE(model, service_name) as model_or_service, service_name,
               COUNT(*) as request_count,
               AVG(duration_ms) as avg_latency_ms,
               SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) as error_count
        FROM requests
        WHERE timestamp > ?
        GROUP BY COALESCE(model, service_name), service_name
        ORDER BY request_count DESC
    """, (cutoff,)).fetchall()]

    # TTFT/prefill/decode come from task_samples (llama.cpp's own per-task
    # timing, parsed from "prompt eval time" / "eval time" log lines), not
    # from `requests` -- the GIN access log structurally can't carry them.
    # Kept as two separate rates (not one blended "tokens/sec") because
    # they behave very differently across models/context sizes. Merged in
    # by service_name since `requests.model` is always null in practice
    # (see README) and model_or_service already falls back to service_name.
    task_metrics_by_service = {
        r["service_name"]: dict(r)
        for r in execute("""
            SELECT service_name,
                   AVG(ttft_ms) as avg_ttft_ms,
                   AVG(prefill_tps) as avg_prefill_tps,
                   AVG(decode_tps) as avg_decode_tps
            FROM task_samples
            WHERE timestamp > ? AND (ttft_ms IS NOT NULL OR prefill_tps IS NOT NULL OR decode_tps IS NOT NULL)
            GROUP BY service_name
        """, (cutoff,)).fetchall()
    }
    for row in by_model:
        tm = task_metrics_by_service.get(row["service_name"], {})
        row["avg_ttft_ms"] = tm.get("avg_ttft_ms")
        row["avg_prefill_tps"] = tm.get("avg_prefill_tps")
        row["avg_decode_tps"] = tm.get("avg_decode_tps")

    # By GPU
    by_gpu = execute("""
        SELECT gpu_id,
               COUNT(*) as request_count,
               AVG(gpu_memory_used_mb) as avg_vram_mb,
               AVG(gpu_utilization_percent) as avg_util,
               AVG(gpu_power_watts) as avg_power_w
        FROM requests
        WHERE timestamp > ? AND gpu_id IS NOT NULL
        GROUP BY gpu_id
    """, (cutoff,)).fetchall()

    # By caller (IP)
    # One row per (client_ip, service_name) -- multiple pools now exist
    # (gpu-unified, meta, and more as they come online), and a caller's
    # traffic pattern per pool is the actually useful signal. The frontend
    # pivots this into one row per IP with a column per service, rather
    # than multiplying rows.
    by_caller = execute("""
        SELECT client_ip, service_name,
               COUNT(*) as request_count,
               AVG(duration_ms) as avg_latency_ms,
               SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) as errors
        FROM requests
        WHERE timestamp > ? AND client_ip IS NOT NULL
        GROUP BY client_ip, service_name
        ORDER BY request_count DESC
        LIMIT 60
    """, (cutoff,)).fetchall()

    # By endpoint
    by_endpoint = execute("""
        SELECT endpoint, method,
               COUNT(*) as request_count,
               AVG(duration_ms) as avg_latency_ms,
               SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) as errors
        FROM requests
        WHERE timestamp > ?
        GROUP BY endpoint, method
        ORDER BY request_count DESC
    """, (cutoff,)).fetchall()

    return {
        "window_seconds": window_seconds,
        "by_model": by_model,
        "by_gpu": [dict(r) for r in by_gpu],
        "by_caller": [dict(r) for r in by_caller],
        "by_endpoint": [dict(r) for r in by_endpoint]
    }


@app.get("/api/metrics/timeseries")
async def get_timeseries(
    metric: str = Query(..., description="Metric: latency, tps, ttft, requests, gpu_util, gpu_mem, gpu_power, gpu_temp"),
    group_by: str = Query("model", description="Group by: model, service, gpu, caller"),
    window_seconds: int = Query(3600, ge=60, le=86400),
    bucket_seconds: int = Query(60, ge=1, le=3600)
):
    """Time-series data for charts."""
    cutoff = time.time() - window_seconds

    if metric in ("latency", "tps", "ttft", "requests"):
        group_col = {"model": "COALESCE(model, service_name)", "service": "service_name",
                      "gpu": "gpu_id", "caller": "client_ip"}.get(group_by, "COALESCE(model, service_name)")
        agg = {"latency": "AVG(duration_ms)", "tps": "0", "ttft": "0", "requests": "COUNT(*)"}[metric]

        rows = execute(f"""
            SELECT
                (CAST(timestamp / ? AS INTEGER) * ?) as bucket,
                {group_col} as grp,
                {agg} as value
            FROM requests
            WHERE timestamp > ?
            GROUP BY bucket, grp
            ORDER BY bucket
        """, (bucket_seconds, bucket_seconds, cutoff)).fetchall()

    elif metric in ("gpu_util", "gpu_mem", "gpu_power", "gpu_temp"):
        # Pure live/snapshot data, served from the in-memory ring -- see
        # storage.query_gpu_samples() -- bucketed here in Python instead of
        # SQL GROUP BY.
        field = {"gpu_util": "gpu_utilization_percent", "gpu_mem": "memory_used_mb",
                  "gpu_power": "power_watts", "gpu_temp": "temperature_c"}[metric]
        buckets: Dict[tuple, List[float]] = {}
        for s in query_gpu_samples(cutoff):
            bucket = int(s["timestamp"] // bucket_seconds) * bucket_seconds
            buckets.setdefault((bucket, s["gpu_index"]), []).append(s[field])
        rows = [{"bucket": b, "grp": g, "value": sum(vals) / len(vals)} for (b, g), vals in buckets.items()]

    else:
        return JSONResponse({"error": "Unknown metric"}, status_code=400)

    # Pivot for frontend
    data: Dict[int, Dict[str, float]] = {}
    for r in rows:
        bucket = int(r["bucket"])
        grp = str(r["grp"]) if r["grp"] is not None else "unknown"
        val = r["value"]
        if bucket not in data:
            data[bucket] = {}
        data[bucket][grp] = val

    return {
        "metric": metric,
        "group_by": group_by,
        "bucket_seconds": bucket_seconds,
        "series": [{"timestamp": ts, **vals} for ts, vals in sorted(data.items())]
    }


@app.get("/api/gpus")
async def get_gpus():
    """Current GPU state -- pure live/snapshot data, served from the
    in-memory ring (see storage.latest_gpu_samples()), not SQL."""
    cutoff = time.time() - 10
    service_by_gpu = {
        r["gpu_id"]: r["service_name"]
        for r in execute("SELECT DISTINCT gpu_id, service_name FROM requests WHERE timestamp > ?", (cutoff,)).fetchall()
    }
    return [
        {**s, "service_name": service_by_gpu.get(s["gpu_index"])}
        for s in latest_gpu_samples()
    ]


@app.get("/api/gpu_vitals")
async def get_gpu_vitals(hours: int = Query(24, ge=1, le=720)):
    """Durable temperature/power history per GPU (see the gpu_vitals table
    comment in storage.py) -- a much longer, coarser-grained view than
    /api/gpus' live ~2s-tick snapshot. max 720h (30 days) matches
    storage.gpu_vitals_retention_days' default."""
    cutoff = time.time() - hours * 3600
    rows = execute(
        "SELECT gpu_index, name, timestamp, temperature_c, power_watts, power_limit_watts "
        "FROM gpu_vitals WHERE timestamp > ? ORDER BY gpu_index, timestamp",
        (cutoff,),
    ).fetchall()

    by_gpu: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        idx = r["gpu_index"]
        entry = by_gpu.setdefault(idx, {"index": idx, "name": r["name"], "samples": [], "power_limit_w": None})
        entry["samples"].append({
            "ts": r["timestamp"], "temp_c": r["temperature_c"], "power_w": r["power_watts"],
        })
        # Latest non-null wins -- a card's power cap essentially never
        # changes, but this way a single bad/missing read never blanks it.
        if r["power_limit_watts"] is not None:
            entry["power_limit_w"] = r["power_limit_watts"]

    result = []
    for idx in sorted(by_gpu):
        entry = by_gpu[idx]
        samples = entry["samples"]
        temps = [s["temp_c"] for s in samples if s["temp_c"] is not None]
        powers = [s["power_w"] for s in samples if s["power_w"] is not None]

        # Trapezoidal integration over actual sample spacing (not assumed
        # fixed-interval) -- correct even across a gap (restart, a missed
        # tick) rather than silently over/under-counting energy there.
        total_kwh = 0.0
        pw_samples = [s for s in samples if s["power_w"] is not None]
        for prev, cur in zip(pw_samples, pw_samples[1:]):
            dt_hours = (cur["ts"] - prev["ts"]) / 3600.0
            if 0 < dt_hours < 1:  # skip anything that looks like a gap, not a real interval
                avg_w = (prev["power_w"] + cur["power_w"]) / 2.0
                total_kwh += (avg_w * dt_hours) / 1000.0

        result.append({
            "index": idx,
            "name": entry["name"],
            "power_limit_w": entry["power_limit_w"],
            "samples": samples,
            "ts_oldest": samples[0]["ts"] if samples else None,
            "ts_newest": samples[-1]["ts"] if samples else None,
            "stats": {
                "min_temp": min(temps) if temps else None,
                "max_temp": max(temps) if temps else None,
                "avg_temp": sum(temps) / len(temps) if temps else None,
                "min_power": min(powers) if powers else None,
                "max_power": max(powers) if powers else None,
                "avg_power": sum(powers) / len(powers) if powers else None,
                "total_kwh": round(total_kwh, 3),
            },
        })
    return {"gpus": result}


@app.get("/api/load_cycles")
async def get_load_cycles(
    limit: int = Query(100, le=2000),
    service: Optional[str] = None,
    outcome: Optional[str] = None,
    since: Optional[float] = None
):
    """Load-cycle history: the real unit of health on this hardware.

    Each row is one model load attempt, from "starting llama-server" through
    to success/failure/eviction -- this is what a reload storm, a load-
    cancel cascade, or a near-zero keep_alive eviction actually look like.
    """
    conditions = []
    params: List[Any] = []
    if service:
        conditions.append("service_name = ?")
        params.append(service)
    if outcome:
        conditions.append("outcome = ?")
        params.append(outcome)
    if since:
        conditions.append("start_ts > ?")
        params.append(since)
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    rows = execute(f"""
        SELECT * FROM load_cycles {where} ORDER BY start_ts DESC LIMIT ?
    """, tuple(params + [limit])).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/health_status")
async def get_health_status():
    """One consolidated answer to 'is this box healthy right now' — the
    hero-card data. Deliberately not a generic metrics dump: every field
    here maps to a specific failure mode this box has actually hit.
    """
    result = {}
    for svc in settings.get_ollama_services():
        if not svc.enabled:
            result[svc.name] = {"enabled": False}
            continue

        latest_cycle = query_one("""
            SELECT * FROM load_cycles WHERE service_name = ? ORDER BY start_ts DESC LIMIT 1
        """, (svc.name,))

        # `load_cycles` only has rows for reloads this monitor has personally
        # witnessed since it started -- a model loaded before that (the
        # common case right after (re)starting the monitor itself) has no
        # matching row, and load_cycles-only logic reported IDLE/no-model for
        # a service that was genuinely, stably loaded. `ollama_state` (a
        # direct /api/ps poll, populated immediately regardless of monitor
        # uptime) is the actual ground truth for "is something resident
        # right now" -- use it as that, and load_cycles only for
        # reload-history detail (loaded_since timing, churn counts).
        state_row = query_one("""
            SELECT models_json FROM ollama_state
            WHERE service_name = ? ORDER BY timestamp DESC LIMIT 1
        """, (svc.name,))
        resident_model = None
        if state_row and state_row["models_json"]:
            models = json.loads(state_row["models_json"])
            if models:
                resident_model = models[0]
        resident_expires_at = None
        if resident_model and resident_model.get("expires_at"):
            from datetime import datetime
            try:
                resident_expires_at = datetime.fromisoformat(
                    resident_model["expires_at"].replace("Z", "+00:00")
                ).timestamp()
            except ValueError:
                pass

        cutoff_5m = time.time() - 300
        reload_count_5m = query_one("""
            SELECT COUNT(*) as c FROM load_cycles WHERE service_name = ? AND start_ts > ?
        """, (svc.name, cutoff_5m))["c"]

        cutoff_15m = time.time() - settings.patterns.ctx_churn_window_seconds
        distinct_ctx_15m = query_one("""
            SELECT COUNT(DISTINCT ctx_requested) as c FROM load_cycles
            WHERE service_name = ? AND start_ts > ? AND ctx_requested IS NOT NULL
        """, (svc.name, cutoff_15m))["c"]

        # Same idea as ctx churn, but tracking model identity instead of
        # context size -- two different models sharing the same context
        # size would otherwise never trip the check above. Reuses the same
        # window/threshold: a single row can never contribute 2 distinct
        # values on its own, so a deliberate model switch every few hours
        # (e.g. a slow bandit comparing sovereign candidates) never fires
        # this -- it takes >=2 separate reload events inside the SAME
        # window, which only genuine rapid flapping produces.
        distinct_model_15m = query_one("""
            SELECT COUNT(DISTINCT model) as c FROM load_cycles
            WHERE service_name = ? AND start_ts > ? AND model IS NOT NULL
        """, (svc.name, cutoff_15m))["c"]

        conn = query_one("""
            SELECT established_count FROM connection_samples
            WHERE service_name = ? ORDER BY timestamp DESC LIMIT 1
        """, (svc.name,))

        # Status derivation, in priority order — matches the actual
        # diagnostic sequence used on this box, worst first.
        if conn and conn["established_count"] >= settings.patterns.connection_pileup_threshold:
            status = "DEGRADED"
            status_reason = f"{conn['established_count']} connections piled up"
        elif latest_cycle and latest_cycle["outcome"] == "pending" and \
                30 < (time.time() - latest_cycle["start_ts"]) <= 300:
            # Upper bound matters: found live that a "pending" row can get
            # stuck forever if the matching "model loaded" journald line is
            # missed (e.g. during one of this monitor's own restarts) --
            # without a ceiling, a stale row shows RELOADING permanently
            # even though /api/ps (resident_model, checked below) proves
            # the model has been sitting there loaded and fine the whole
            # time. 300s is comfortably above the longest real reload
            # observed on this box (~205s for the 80B); past that, fall
            # through to ground truth instead of trusting the stale row.
            status = "RELOADING"
            status_reason = f"loading for {time.time() - latest_cycle['start_ts']:.0f}s"
        elif reload_count_5m >= settings.patterns.reload_storm_count_threshold:
            status = "DEGRADED"
            status_reason = f"{reload_count_5m} reloads in 5 min"
        elif distinct_ctx_15m >= settings.patterns.ctx_churn_distinct_values_threshold:
            status = "DEGRADED"
            status_reason = f"{distinct_ctx_15m} different context sizes in 15 min"
        elif distinct_model_15m >= settings.patterns.ctx_churn_distinct_values_threshold:
            status = "DEGRADED"
            status_reason = f"{distinct_model_15m} different models in 15 min"
        elif resident_model:
            # Ground truth: /api/ps says something is loaded right now, and
            # none of the worse conditions above applied. True whether or
            # not this monitor happened to witness the load itself.
            status = "STABLE"
            status_reason = None
        else:
            status = "IDLE"
            status_reason = None

        # Idle means /api/ps shows nothing resident: don't fall back to the last
        # load cycle, whose model/ctx/timing describe a model that is gone
        # (and whose model can be a raw sha256 blob name).
        loaded_since = None
        if resident_model and latest_cycle and latest_cycle["outcome"] == "success" and not latest_cycle["evicted_ts"]:
            loaded_since = latest_cycle["load_completed_ts"]

        result[svc.name] = {
            "enabled": True,
            "status": status,
            "status_reason": status_reason,
            "model": resident_model["name"] if resident_model else None,
            "ctx": resident_model.get("context_length") if resident_model else None,
            "loaded_since": loaded_since,
            "keep_alive_expires_at": resident_expires_at,
            "reload_count_5m": reload_count_5m,
            "distinct_ctx_15m": distinct_ctx_15m,
            "distinct_model_15m": distinct_model_15m,
            "established_connections": conn["established_count"] if conn else 0,
        }
    return result


@app.get("/api/task_samples")
async def get_task_samples(window_seconds: int = Query(3600, ge=60, le=86400)):
    """Recent per-task token counts, for telling real varied work apart
    from a fixed-signature health-check heartbeat (same token count every
    time). Also flags the single most common signature in the window as
    the likely heartbeat, so the UI doesn't need to guess."""
    cutoff = time.time() - window_seconds
    rows = execute("""
        SELECT timestamp, service_name, task_id, total_tokens
        FROM task_samples WHERE timestamp > ? ORDER BY timestamp
    """, (cutoff,)).fetchall()
    samples = [dict(r) for r in rows]

    from collections import Counter
    signature_counts = Counter(s["total_tokens"] for s in samples)
    likely_heartbeat_signature = signature_counts.most_common(1)[0][0] if signature_counts else None

    return {
        "samples": samples,
        "likely_heartbeat_signature": likely_heartbeat_signature,
        "real_count": sum(1 for s in samples if s["total_tokens"] != likely_heartbeat_signature),
        "heartbeat_count": sum(1 for s in samples if s["total_tokens"] == likely_heartbeat_signature),
    }


@app.get("/api/connections")
async def get_connections(window_seconds: int = Query(3600, ge=60, le=172800)):
    """Connection-count time series, per service — the pileup signal.
    Backed by a connection_window_hours (default 48h) ring, at
    connection_bucket_seconds (default 30s) resolution."""
    cutoff = time.time() - window_seconds
    rows = execute("""
        SELECT timestamp, service_name, established_count
        FROM connection_samples WHERE timestamp > ? ORDER BY timestamp
    """, (cutoff,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/gpu_hardware")
async def get_gpu_hardware():
    """Latest hardware-health sample per GPU: ECC + page retirement.

    This is a checklist, not a chart — these values change rarely, and the
    interesting state is binary (clean vs. not), not a trend line. The
    table is a plain upsert keyed by gpu_index, so this is just every row.
    """
    rows = execute("SELECT * FROM gpu_hardware_samples ORDER BY gpu_index").fetchall()
    return [dict(r) for r in rows]


@app.get("/api/ollama/services")
async def get_ollama_services():
    """Ollama service status and loaded models. The table is a plain
    upsert keyed by service_name, so this is just every row."""
    rows = execute("SELECT * FROM ollama_state").fetchall()
    return [dict(r) for r in rows]


@app.get("/api/patterns")
async def get_patterns(
    limit: int = Query(50, le=500),
    since: Optional[float] = None,
    pattern_type: Optional[str] = None,
    severity: Optional[str] = None,
    acknowledged: Optional[bool] = None
):
    """Get detected patterns/anomalies."""
    conditions = []
    params = []

    if since:
        conditions.append("timestamp > ?")
        params.append(since)
    if pattern_type:
        conditions.append("pattern_type = ?")
        params.append(pattern_type)
    if severity:
        conditions.append("severity = ?")
        params.append(severity)
    if acknowledged is not None:
        conditions.append("acknowledged = ?")
        params.append(acknowledged)

    where = "WHERE " + " AND ".join(conditions) if conditions else ""

    rows = execute(f"""
        SELECT * FROM patterns
        {where}
        ORDER BY timestamp DESC
        LIMIT ?
    """, tuple(params + [limit])).fetchall()

    return [dict(r) for r in rows]


@app.post("/api/patterns/{pattern_id}/acknowledge")
async def acknowledge_pattern(pattern_id: int):
    execute("UPDATE patterns SET acknowledged = 1 WHERE id = ?", (pattern_id,))
    return {"ok": True}


@app.get("/api/watchdog_actions")
async def get_watchdog_actions(limit: int = Query(50, le=500)):
    """Full audit trail for src/watchdog.py -- every restart attempt,
    whether it actually ran or was suppressed (cooldown/daily cap), so
    it's always clear why (or why not) a service got restarted."""
    rows = execute(
        "SELECT * FROM watchdog_actions ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


# =============================================================================
# OLLAMA GATEWAY — the one blocking path in this app
# =============================================================================
#
# Everything else in this file is deliberately passive (see PROMPT INSIGHT
# below): a mirrored copy this app can't affect real traffic with. This
# endpoint is the opposite on purpose -- it's the actual reverse-proxy hop
# for ollama-mirror.conf's `proxy_pass`, so it's in a position to refuse a
# request before it reaches Ollama. That also means: if this app is down,
# remote callers lose Ollama access entirely (nginx's `mirror` directive
# can't enforce anything -- it fires a non-blocking copy and ignores the
# response, so there was no way to do this without becoming a real hop).
#
# Two independent checks happen here, both keyed off the `model` field of a
# JSON body:
#   - access_control.remote_model_allowlist: only requests from a non-loopback
#     client IP are checked against this; a local (127.0.0.1/::1) caller is
#     never restricted by it. This is about WHO may ask for WHAT.
#   - access_control.single_model_mode / min_model_switch_interval_hours:
#     applies to every caller alike, local or remote. This is a resource
#     throttle (this box can't hold multiple models' weights in RAM at once),
#     not an access restriction, so it doesn't care who's asking.
# Everything else about the request (path, method, headers, streaming body)
# is passed through unchanged. GET /proxy/model-status lets a caller check
# the currently-loaded model (and, if remote, the allowlist) before firing a
# real request, instead of guessing and getting a 403/429.

_HOP_BY_HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "upgrade", "content-length", "host"}

# Tracks whatever model the single-model-mode throttle below last allowed
# through -- in-process only, not persisted. Reset to "no current model" on
# every monitor restart; that just means the next request is a free switch,
# matching the fact that a restarted Ollama has nothing resident either.
_model_switch_lock = asyncio.Lock()
_model_switch_state: Dict[str, Any] = {"current_model": None, "last_switch_at": 0.0}


def _local_ollama_upstream() -> str:
    svc = settings.get_ollama_service(settings.access_control.gateway_service)
    port = svc.port if svc else 11435
    return f"http://127.0.0.1:{port}"


_pool_switch = pool_routing.PoolSwitchState()
_pool_in_flight: Dict[str, int] = {}
_MERGED_LIST_PATHS = ("api/tags", "api/ps")


async def _log_gateway_block(service_name: str, path: str, method: str, client_ip: Optional[str],
                             status_code: int, model: Optional[str], error: str) -> None:
    req_info = {
        "timestamp": time.time(), "service_name": service_name,
        "endpoint": f"/{path}", "method": method,
        "client_ip": client_ip, "status_code": status_code,
        "model": model, "error": error,
    }
    ring_insert("requests", req_info, capacity=settings.storage.raw_ring_capacity)
    await broadcast_ws({"type": "request", "data": req_info})


async def _merged_pool_list(path: str, services) -> Dict[str, Any]:
    """/api/tags or /api/ps across every serving pool, each entry tagged with its pool; an unreachable pool is skipped."""
    async def one(svc):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as c:
                r = await c.get(f"http://127.0.0.1:{svc.port}/{path}")
                return svc.name, r.json()
        except Exception:
            return svc.name, {}
    pairs = await asyncio.gather(*(one(s) for s in services if s.enabled and s.serves))
    return pool_routing.merge_model_lists(dict(pairs))


async def _model_switch_block_info(model: Optional[str]) -> Optional[Dict[str, Any]]:
    """None = request may proceed (and `current_model` is updated if this is
    the first request, or a request for the already-loaded model). A dict
    means it's blocked -- some other model is loaded and the configured
    cooldown since the last switch hasn't elapsed yet."""
    cfg = settings.access_control
    if not model or not cfg.single_model_mode or cfg.min_model_switch_interval_hours <= 0:
        return None
    async with _model_switch_lock:
        current = _model_switch_state["current_model"]
        if current is None or current == model:
            _model_switch_state["current_model"] = model
            if current is None:
                # First request this process has seen -- this model becomes
                # "loaded" right now, so the cooldown for switching AWAY from
                # it starts counting from here, not from the epoch.
                _model_switch_state["last_switch_at"] = time.time()
            return None
        min_interval_seconds = cfg.min_model_switch_interval_hours * 3600
        elapsed = time.time() - _model_switch_state["last_switch_at"]
        if elapsed < min_interval_seconds:
            return {
                "current_model": current,
                "requested_model": model,
                "retry_after_seconds": int(min_interval_seconds - elapsed),
            }
        _model_switch_state["current_model"] = model
        _model_switch_state["last_switch_at"] = time.time()
        return None


async def _advertised_models(services) -> List[Dict[str, Any]]:
    async def one(svc):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as c:
                r = await c.get(f"http://127.0.0.1:{svc.port}/api/tags")
                if r.status_code == 404:
                    return svc.name, None
                return svc.name, r.json()
        except Exception:
            return svc.name, {}  # unreachable: advertise nothing for it
    pairs = await asyncio.gather(*(one(s) for s in services if s.enabled and s.serves))
    return pool_routing.advertised_models(services, settings.access_control.paused_models, dict(pairs))


@app.get("/proxy/model-status")
async def ollama_model_status(request: Request):
    """Lets any caller -- before firing a real generate/chat request -- check
    which model is currently loaded and (for a remote caller) the allowlist
    it's restricted to, so it can retry with a model that will actually be
    accepted instead of guessing."""
    client_ip = request.headers.get("x-real-ip") or (request.client.host if request.client else None)
    is_remote = client_ip not in (None, "127.0.0.1", "::1")
    cfg = settings.access_control
    current = _model_switch_state["current_model"]
    switch_allowed_in_seconds = 0
    if cfg.single_model_mode and current is not None:
        min_interval_seconds = cfg.min_model_switch_interval_hours * 3600
        elapsed = time.time() - _model_switch_state["last_switch_at"]
        switch_allowed_in_seconds = max(0, int(min_interval_seconds - elapsed))
    payload: Dict[str, Any] = {
        "current_model": current,
        "single_model_mode": cfg.single_model_mode,
        "min_model_switch_interval_hours": cfg.min_model_switch_interval_hours,
        "switch_allowed_in_seconds": switch_allowed_in_seconds,
    }
    if is_remote:
        payload["remote_model_allowlist"] = cfg.remote_model_allowlist
    services = settings.get_ollama_services()
    if pool_routing.routing_enabled(services):
        payload.update(pool_routing.catalog(services, cfg.paused_models, _pool_switch, in_flight=_pool_in_flight, tiers=cfg.tiers))
    return JSONResponse(content=payload)


@app.api_route("/proxy/ollama/{path:path}", methods=["GET", "POST", "HEAD", "PUT", "DELETE", "PATCH"])
async def ollama_gateway(path: str, request: Request):
    client_ip = request.headers.get("x-real-ip") or (request.client.host if request.client else None)
    is_remote = client_ip not in (None, "127.0.0.1", "::1")
    body_bytes = await request.body()

    model = None
    if body_bytes:
        try:
            body = json.loads(body_bytes)
            model = body.get("model") or (body.get("name") if path == "api/show" else None)
        except Exception:
            model = None

    services = settings.get_ollama_services()
    routed_svc = None
    requested_name = model
    resolved_via_tier = None
    if model and pool_routing.routing_enabled(services):
        resolved = pool_routing.resolve_tier(settings.access_control.tiers, model, services, _pool_in_flight)
        if resolved:
            resolved_via_tier = resolved[0]
            model = resolved[1]
            try:
                body_bytes = json.dumps({**json.loads(body_bytes), "model": model}).encode()
            except Exception:
                pass
    if pool_routing.routing_enabled(services):
        default_name = settings.access_control.gateway_service
        if model and pool_routing.is_paused(settings.access_control.paused_models, model):
            await _log_gateway_block(default_name, path, request.method, client_ip, 503, model, "blocked: model paused")
            return JSONResponse(status_code=503, content={
                "error": "model_paused", "model": model,
                "message": f"model '{model}' is paused and is not served by any pool right now",
            })
        if not model and request.method == "GET" and path in ("api/tags", "v1/models"):
            models = await _advertised_models(services)
            return JSONResponse(content={"models": models} if path == "api/tags" else pool_routing.openai_model_list(models))
        if not model and request.method == "GET" and path in _MERGED_LIST_PATHS:
            return JSONResponse(content=await _merged_pool_list(path, services))
        if model:
            routed_svc = resolved_via_tier or pool_routing.service_for_model(services, model)
            if routed_svc is None:
                await _log_gateway_block(default_name, path, request.method, client_ip, 404, model, "blocked: model not served by any pool")
                return JSONResponse(status_code=404, content={
                    "error": f"model '{model}' is not served by any pool",
                    "served_patterns": {s.name: s.serves for s in services if s.enabled and s.serves},
                })

    if is_remote and model and not pool_routing.is_allowed(settings.access_control.remote_model_allowlist, requested_name):
        # Log the actual parsed model directly, right here -- this request
        # never reaches Ollama, so there is no later access-log line or
        # pending prompt_summaries row to correlate it against. (A previous
        # version relied on log_capture_orchestrator's nginx-access-log 403
        # handling for this, which has no request body to read and so
        # guessed the model from whatever local prompt happened to be
        # pending nearest in time -- misattributing it to unrelated, often
        # allowed, local traffic.)
        req_info = {
            "timestamp": time.time(), "service_name": routed_svc.name if routed_svc else settings.access_control.gateway_service,
            "endpoint": f"/{path}", "method": request.method,
            "client_ip": client_ip, "status_code": 403,
            "model": model, "error": "blocked: model not in remote_model_allowlist",
        }
        ring_insert("requests", req_info, capacity=settings.storage.raw_ring_capacity)
        await broadcast_ws({"type": "request", "data": req_info})
        return JSONResponse(
            status_code=403,
            content={
                "error": f"model '{requested_name}' is not permitted for remote clients",
                "remote_model_allowlist": settings.access_control.remote_model_allowlist,
            },
        )

    if routed_svc and path == "api/show":
        # Metadata only: answered here so it never counts as a model switch.
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as c:
            r = await c.post(f"http://127.0.0.1:{routed_svc.port}/{path}", content=body_bytes,
                             headers={"content-type": "application/json"})
        if r.status_code == 404 and "File Not Found" in r.text:  # llama.cpp's answer for an unknown endpoint
            return JSONResponse(content=pool_routing.minimal_show(routed_svc))
        return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    switch_block = await (_pool_switch.check(routed_svc, model) if routed_svc else _model_switch_block_info(model))
    if switch_block is not None:
        req_info = {
            "timestamp": time.time(), "service_name": routed_svc.name if routed_svc else settings.access_control.gateway_service,
            "endpoint": f"/{path}", "method": request.method,
            "client_ip": client_ip, "status_code": 429,
            "model": model, "error": "blocked: model switch cooldown active",
        }
        ring_insert("requests", req_info, capacity=settings.storage.raw_ring_capacity)
        await broadcast_ws({"type": "request", "data": req_info})
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(switch_block["retry_after_seconds"])},
            content={
                "error": (
                    f"model switch blocked: '{switch_block['current_model']}' is "
                    f"currently loaded; retry with that model, or wait "
                    f"{switch_block['retry_after_seconds']}s to switch to "
                    f"'{switch_block['requested_model']}'"
                ),
                "current_model": switch_block["current_model"],
                "requested_model": switch_block["requested_model"],
                "retry_after_seconds": switch_block["retry_after_seconds"],
            },
        )

    if routed_svc and settings.prompt_insight.enabled and not request.headers.get("x-real-ip") and body_bytes:
        # Not through the reverse proxy, so no mirror copy will ever arrive: record the prompt here.
        try:
            _record_prompt_summary(f"/{path}", routed_svc.name, client_ip, json.loads(body_bytes))
        except Exception:
            pass
    upstream_headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS}
    client = httpx.AsyncClient(timeout=httpx.Timeout(3600.0))
    pool_name = routed_svc.name if routed_svc else None
    log_request = bool(routed_svc and routed_svc.gateway_logs_requests)
    started_at = time.time()
    first_byte_at: List[float] = []
    if pool_name:
        _pool_in_flight[pool_name] = _pool_in_flight.get(pool_name, 0) + 1
    upstream_req = client.build_request(
        request.method,
        f"http://127.0.0.1:{routed_svc.port}/{path}" if routed_svc else f"{_local_ollama_upstream()}/{path}",
        params=request.query_params,
        content=body_bytes,
        headers=upstream_headers,
    )
    try:
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.ConnectError:
        await client.aclose()
        if pool_name:
            _pool_in_flight[pool_name] -= 1
        return JSONResponse(status_code=502, content={"error": "local Ollama is unreachable"})
    except BaseException:
        await client.aclose()
        if pool_name:
            _pool_in_flight[pool_name] -= 1
        raise

    async def _relay():
        try:
            async for chunk in upstream_resp.aiter_raw():
                if not first_byte_at:
                    first_byte_at.append(time.time())
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()
            if pool_name:
                _pool_in_flight[pool_name] -= 1
            if log_request:
                ended_at = time.time()
                ring_insert("requests", {
                    "timestamp": started_at, "service_name": pool_name, "endpoint": f"/{path}",
                    "method": request.method, "client_ip": client_ip, "model": model,
                    "status_code": upstream_resp.status_code,
                    "ttft_ms": (first_byte_at[0] - started_at) * 1000 if first_byte_at else None,
                    "duration_ms": (ended_at - started_at) * 1000,
                }, capacity=settings.storage.raw_ring_capacity)

    response_headers = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS}
    if resolved_via_tier:
        response_headers["x-resolved-pool"] = resolved_via_tier.name
        response_headers["x-resolved-model"] = model
    return StreamingResponse(
        _relay(),
        status_code=upstream_resp.status_code,
        headers=response_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


# =============================================================================
# PROMPT INSIGHT — recent-prompts panel
# =============================================================================
#
# This app never sees request bodies on its own -- Ollama's own logs never
# contain them, at any verbosity (confirmed live against this box's actual
# journald output). /api/prompt_mirror exists to receive a non-blocking
# COPY of each request from a reverse proxy's `mirror` directive (see
# README "Prompt insight"). The proxy discards whatever this endpoint
# returns, so it never affects real request latency or reliability -- if
# this app is down, real traffic is entirely unaffected.
#
# Deliberately never stores the raw prompt/response body -- only a short
# derived summary (mechanical truncation, or a real ~8-word summary from
# `prompt_insight.summarizer_service` if configured and reachable). This is
# inference traffic that can carry proprietary source or secrets; the full
# body only ever exists transiently in-process for one request.

def _truncate_to_words(text: str, max_words: int, max_chars: int) -> str:
    text = " ".join(text.split())
    if not text:
        return "(empty prompt)"
    words = text.split(" ")
    was_word_truncated = len(words) > max_words
    truncated = " ".join(words[:max_words])
    was_char_truncated = len(truncated) > max_chars
    if was_char_truncated:
        truncated = truncated[:max_chars].rstrip()
    if was_word_truncated or was_char_truncated:
        truncated += "…"
    return truncated


_MIN_MEANINGFUL_PROMPT_CHARS = 15


def _message_text(message: Dict[str, Any]) -> Optional[str]:
    """`content` is usually a plain string, but some clients send the
    newer content-block list shape instead: [{"type": "text", "text":
    "..."}, ...]. Flatten either form to plain text.

    An assistant turn that's calling a tool often has empty/null `content`
    entirely -- the actual signal is in `tool_calls` instead (name +
    arguments). Falls back to that so an agent-loop turn like "run pytest
    on tests/foo.py" doesn't just disappear as empty."""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        text = "\n".join(p for p in parts if p)
        if text:
            return text
    tool_calls = message.get("tool_calls")
    if tool_calls:
        parts = []
        for tc in tool_calls:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            parts.append(f"{fn.get('name', '?')}({fn.get('arguments', '')})")
        return "tool_call: " + ", ".join(parts)
    return None


def _extract_prompt_text(endpoint: str, body: Dict[str, Any]) -> Optional[str]:
    if endpoint.endswith("/api/generate"):
        return body.get("prompt")
    # /api/chat (Ollama native) and /v1/chat/completions (OpenAI-compatible)
    # use the identical {"messages": [{"role":..., "content":...}]} shape --
    # same extraction either way.
    if endpoint.endswith("/api/chat") or endpoint.endswith("/v1/chat/completions"):
        messages = body.get("messages") or []
        # ONE reverse-chronological pass across every role -- recency has
        # to mean position in the array, not "role, then recency within
        # that role." An earlier version scanned all of history for any
        # substantial user-role message first, only falling back to
        # tool/assistant content if none existed anywhere -- which meant a
        # single old one-off "user" turn (e.g. a coordinator prompt) would
        # keep winning forever over every genuinely newer tool-call/
        # assistant turn after it, since that first pass never stopped to
        # compare positions. A client that resends full history every turn
        # (opencode among them) can also have its most recent turns be
        # bare continuation markers ("resume", "continue", ...) with no
        # further human input at all -- what's actually varying call to
        # call is the agent's own tool calls/results, already sitting in
        # this same already-mirrored array as non-"user" roles.
        fallback_text, fallback_role = None, None
        for m in reversed(messages):
            role = m.get("role")
            text = _message_text(m)
            if not text:
                continue
            if fallback_text is None:
                fallback_text, fallback_role = text, role
            if len(text.strip()) >= _MIN_MEANINGFUL_PROMPT_CHARS:
                return text if role == "user" else f"[{role}] {text}"

        if fallback_text is None:
            return None
        # Last resort: even the newest message was short (e.g. a genuinely
        # brief prompt, or a bare "resume") -- still better than nothing.
        return fallback_text if fallback_role == "user" else f"[{fallback_role}] {fallback_text}"
    return None


def _looks_like_verbatim_echo(text: str, prompt_text: str) -> bool:
    """Reject LLM output that's clearly not a real explanation, for
    _run_summarizer's on-demand "Interpret and explain" result. Observed
    live on this box: small models asked to explain a diff- or JSON-shaped
    prompt sometimes slip into completion mode and echo/continue the input
    instead of describing it. Two tells:
    - structural: a code fence -- a real explanation never legitimately
      needs one, this is always a sign the model started completing code
      instead of describing it. (A bare newline is NOT checked here on
      its own anymore -- the instruction now explicitly allows "a short
      paragraph," so multi-line prose is an expected, good result, not a
      red flag. That used to be true back when this only ever asked for a
      strict one-line label; it stopped being a reliable echo signal the
      moment a longer explanation became the actual goal.)
    - content: the output is itself a long verbatim substring of the
      prompt it was asked to explain. Catches echoes the fence check
      misses entirely -- observed live: given a diff-shaped prompt, the
      model echoed just its filename line back ("diff -u tests/test_x.py
      .orig tests/test_x.py"), no fence, so the structural check alone let
      it straight through.
    20 chars is deliberately short -- a genuine explanation reusing a
    filename or a few words from the prompt is normal and fine; this is
    aimed at "the whole output is a chunk of the input," not "shares
    vocabulary with it." A false positive here just means falling back to
    the mechanical truncation, which is already a reasonable result on its
    own -- not something worth tuning finer than this.
    """
    stripped = text.strip()
    if "```" in stripped:
        return True
    if len(stripped) >= 20 and stripped in prompt_text:
        return True
    return False


class _SummarizerBusy(Exception):
    pass


class _SummarizerUnavailable(Exception):
    pass


async def _run_summarizer(prompt_text: str) -> Optional[str]:
    """The actual LLM call, shared by on-demand interpretation
    (/api/prompt_interpret) -- no longer run automatically per mirrored
    prompt (see prompt_mirror()): every mirrored prompt used to fire this
    as a background task unconditionally, which meant GPU0 (ollama-meta)
    was doing real, continuous inference work for summaries almost nobody
    actually read. Now purely pull, triggered by a dashboard click.
    Raises _SummarizerUnavailable (not configured) or _SummarizerBusy
    (already running one interpretation) rather than silently returning
    None, since a user who clicked a button is owed a reason, not a
    swallowed failure."""
    cfg = settings.prompt_insight
    summarizer = settings.get_ollama_service(cfg.summarizer_service) if cfg.summarizer_service else None
    if not summarizer:
        raise _SummarizerUnavailable()
    global SUMMARIZER_BUSY
    if SUMMARIZER_BUSY:
        raise _SummarizerBusy()
    instruction = (
        "Explain, in clear plain language, what the following prompt is actually "
        "asking for and why -- a real reader-friendly explanation, not a one-line "
        "label: a short paragraph is fine. No code, no markdown, no diffs, no "
        "quotes -- plain text only, and never repeat any of the prompt's own text "
        "verbatim:\n\n" + prompt_text[:4000]
    )
    SUMMARIZER_BUSY = True
    try:
        async with httpx.AsyncClient(timeout=cfg.summarizer_timeout_seconds) as client:
            resp = await client.post(
                f"http://127.0.0.1:{summarizer.port}/api/generate",
                json={"model": summarizer.model, "prompt": instruction, "stream": False,
                      # num_ctx pinned, not left to Ollama's auto-sizing (based on prompt
                      # length) -- with OLLAMA_MAX_LOADED_MODELS=1, every size change forces
                      # a full model reload. Observed live: alternating short/long mirrored
                      # prompts flipped this between 4096 and 32768 on nearly every call
                      # (~2s reload each), putting this service into DEGRADED via ctx_churn.
                      # 16384 must match ollama-meta.service's OLLAMA_CONTEXT_LENGTH default
                      # (used by any caller that omits num_ctx, e.g. .117) -- any mismatch
                      # between the two reproduces the same reload flap at different numbers.
                      "options": {"num_predict": cfg.interpret_num_predict, "num_ctx": 16384}},
            )
        resp.raise_for_status()
        raw = resp.json().get("response", "")
        if _looks_like_verbatim_echo(raw, prompt_text):
            return None  # model echoed/continued the input -- nothing useful to show
        summary = _truncate_to_words(raw, cfg.interpret_max_words, cfg.interpret_max_chars)
        return summary if summary and summary != "(empty prompt)" else None
    finally:
        SUMMARIZER_BUSY = False


@app.post("/api/prompt_mirror")
async def prompt_mirror(request: Request):
    """Receives a mirrored copy of a real request from the reverse proxy.
    Always returns fast. Every row gets the mechanical-truncation summary
    only -- no automatic LLM call (see _run_summarizer / POST
    /api/prompt_interpret/{row_id} for the on-demand version, triggered by
    a dashboard click). Summarizing every mirrored prompt unconditionally
    used to mean GPU0 (ollama-meta) ran real inference continuously for
    summaries almost nobody read; pull beats push here."""
    if not settings.prompt_insight.enabled:
        return {"ok": True}
    try:
        body = await request.json()
    except Exception:
        return {"ok": True}  # not JSON (e.g. a mirrored GET /api/tags) -- nothing to summarize

    endpoint = request.headers.get("x-original-uri", request.url.path)
    # The proxy's header names one fixed backend; with several pools only the model says where the request goes.
    service_name = pool_routing.mirror_service_name(
        settings.get_ollama_services(), body.get("model"), request.headers.get("x-service-name", "unknown"))
    client_ip = request.headers.get("x-real-ip") or (request.client.host if request.client else None)
    _record_prompt_summary(endpoint, service_name, client_ip, body)
    return {"ok": True}


def _record_prompt_summary(endpoint: str, service_name: str, client_ip: Optional[str], body: Dict[str, Any]) -> None:
    prompt_text = _extract_prompt_text(endpoint, body)
    if not prompt_text:
        return
    cfg = settings.prompt_insight
    timestamp = time.time()
    row_id = ring_insert("prompt_summaries", {
        "timestamp": timestamp,
        "service_name": service_name,
        "model": body.get("model"),
        "endpoint": endpoint,
        "summary": _truncate_to_words(prompt_text, cfg.fallback_max_words, cfg.fallback_max_chars),
        "source": "truncated",
        "client_ip": client_ip,
        "status": "pending",
    }, capacity=cfg.ring_capacity)
    cache_raw_prompt(row_id, timestamp, prompt_text)


@app.get("/api/prompt_summaries")
async def get_prompt_summaries(limit: int = Query(20, le=200)):
    rows = execute("SELECT * FROM prompt_summaries ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/requested_models")
async def get_requested_models(window_seconds: int = Query(3600, le=86400)):
    """Per service, every distinct model actually *requested* in the
    mirrored traffic, with a count and whether it matches what's actually
    resident right now. This is deliberately a different signal than
    `distinct_model_15m` in health_status (which comes from `load_cycles`,
    i.e. real load attempts only) -- a caller whose request mismatches
    badly enough gets rejected by Ollama before ever attempting a load, so
    it never appears there. Reading it from `prompt_summaries` instead
    catches wasted-but-rejected traffic too, which is exactly what the
    `rejected_model_mismatch` pattern also watches for -- this endpoint is
    what the dashboard's "Requested Models" panel renders."""
    cutoff = time.time() - window_seconds
    rows = execute("""
        SELECT service_name, model, COUNT(*) as request_count, MAX(timestamp) as last_seen
        FROM prompt_summaries
        WHERE timestamp > ? AND model IS NOT NULL
        GROUP BY service_name, model
        ORDER BY service_name, request_count DESC
    """, (cutoff,)).fetchall()

    result = []
    for r in rows:
        resident = resident_model(r["service_name"])
        result.append({
            "service_name": r["service_name"],
            "model": r["model"],
            "request_count": r["request_count"],
            "last_seen": r["last_seen"],
            "matches_resident": resident is not None and r["model"] == resident,
        })
    return result


@app.get("/api/prompt_raw/{row_id}")
async def get_prompt_raw(row_id: int, timestamp: float = Query(...)):
    """The actual mirrored prompt text behind a Recent Prompts row's
    summary -- in memory only (see storage.cache_raw_prompt), never in
    data/monitor.db. `timestamp` must match the row exactly, guarding
    against a ring slot that's since been overwritten by a newer prompt."""
    text = get_raw_prompt(row_id, timestamp)
    if text is None:
        return JSONResponse({"error": "not available (evicted or predates last restart)"}, status_code=404)
    return {"text": text}


@app.post("/api/prompt_interpret/{row_id}")
async def interpret_prompt(row_id: int, timestamp: float = Query(...)):
    """On-demand LLM interpretation of one Recent Prompts row, via GPU0's
    summarizer (see _run_summarizer) -- replaces the old always-on
    background summarization. Deliberately synchronous (the caller is a
    button click expecting a result, not a fire-and-forget mirror
    response): real latency here (summarizer load + generate) is the
    accepted tradeoff for not running this on every mirrored prompt.

    Writes to the row's `interpretation` column, NOT `summary` -- summary
    drives the compact, unbounded-width Recent Prompts list row (no CSS
    clipping there; a long explanation would blow that row out far wider
    than its neighbors). `interpretation` persists separately so reopening
    an already-interpreted row shows the saved explanation without
    re-running the LLM call."""
    text = get_raw_prompt(row_id, timestamp)
    if text is None:
        return JSONResponse({"error": "raw prompt not available (evicted or predates last restart)"}, status_code=404)
    try:
        interpretation = await _run_summarizer(text)
    except _SummarizerUnavailable:
        return JSONResponse({"error": "no summarizer configured (prompt_insight.summarizer_service)"}, status_code=503)
    except _SummarizerBusy:
        return JSONResponse({"error": "summarizer is busy with another interpretation, try again shortly"}, status_code=503)
    if interpretation is None:
        return JSONResponse({"error": "summarizer returned nothing usable"}, status_code=502)
    upgrade_ring_row("prompt_summaries", row_id, timestamp, {"interpretation": interpretation})
    return {"interpretation": interpretation}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ws_connections.append(ws)
    try:
        while True:
            await ws.receive_text()  # Keep alive
    except WebSocketDisconnect:
        ws_connections.remove(ws)


# =============================================================================
# HEALTH / STATUS
# =============================================================================

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "timestamp": time.time(),
        "started_at": STARTED_AT,
        "collectors": {
            "gpu": gpu_collector._initialized,
            "ollama": True,
            "log_tailer": True
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8082, log_level="info")