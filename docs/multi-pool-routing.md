# Multi-pool routing: one exposed port, several Ollama services

Status: implemented in `src/pool_routing.py` and `ollama_gateway()` in `src/main.py`. Opt-in: nothing changes until at least one `ollama.services` entry has a `serves` list.

## What it does
Clients keep talking to ONE address (the reverse proxy's public port, which forwards to the monitor's gateway `/proxy/ollama/...`). The gateway reads the `model` field of the request body and forwards the request to the Ollama service (pool) that serves that model. Each pool is its own Ollama (or Ollama-compatible) service on its own internal port with its own GPUs, its own `OLLAMA_NUM_PARALLEL` and `OLLAMA_MAX_QUEUE`. Pools do not compete with each other; clients never see the pools.

```
client --> reverse proxy :11434 --> gateway (/proxy/ollama/...) --+--> pool-a :18441 (GPUs 1-3)   serves model-a*
                                     reads body.model              +--> pool-b :18442 (GPUs 4-6)   serves model-b:*
                                                                   +--> meta   :11435 (GPU 0)      serves small-model
```

## Configuration (`config.yaml`, gitignored; template: `config.yaml.example`)
Per service in `ollama.services`:
| key | meaning |
|---|---|
| `serves` | list of fnmatch patterns of the model names this service answers. Routing is active as soon as any enabled service has a non-empty list. Patterns must not overlap between services. |
| `pinned` | `true`: the resident model never switches (no cooldown tracking). |
| `switch_interval_hours` | this pool's own cooldown between loading a different model; `0` = no throttle. Ignored when `pinned`. |
| `gateway_logs_requests` | `true`: the gateway writes this service's `requests` rows itself (status, duration, time to first byte). For backends without an Ollama-style journal to tail, such as a llama.cpp server. |
| `enabled` | `false`: the service is skipped by routing and by the watchdog (keep a retired pool listed this way so the watchdog never restarts it). |

Under `access_control`:
| key | meaning |
|---|---|
| `paused_models` | fnmatch patterns answered with HTTP 503 `model_paused` for every caller; no pool is contacted. For taking a model out of service on purpose. |
| `remote_model_allowlist` | which models non-loopback callers may request; entries are exact names or fnmatch patterns. Must list every routed model a remote caller should use. |
| `tiers` | tier aliases: `{name: [service names]}`. A client asks for the tier name instead of a model tag; the gateway picks the least busy enabled listed service (ties keep list order), rewrites the request's `model` to that service's own model name (its first exact `serves` entry, else its `model`) and answers with headers `X-Resolved-Pool` and `X-Resolved-Model`. The remote allowlist is checked against the name the client asked for, so a deployment can allow only tier names and keep concrete model tags unreachable from the network. |
| `gateway_service` | the default pool for requests that carry no model and are not a merged list (for example `/api/version`). |
The global `single_model_mode` / `min_model_switch_interval_hours` throttle applies only to requests that are not routed; routed models use the per-pool cooldown.

## What the dashboard sees
Requests that arrive through the reverse proxy are mirrored to `/api/prompt_mirror` and fill the recent-prompts panel. Requests sent straight to the gateway (no `X-Real-IP` header, for example local tools on the same host) have no mirror copy, so the gateway records their prompt summary itself when `prompt_insight` is enabled; proxy traffic is never recorded twice.

## Request handling order
1. Parse `model` from the JSON body (if any). If it is a tier alias, resolve it to a service and rewrite the model (see `tiers`).
2. `paused_models` match: 503.
3. No model and `GET /api/tags` or `GET /v1/models`: only what a request can reach. A backend with its own tag list contributes the names that route to it (paused names left out); a backend without one contributes its concrete name (first exact `serves` entry, else `model`). `GET /api/ps` is the merged list of the backends that have it. Each entry names its pool; an unreachable pool is skipped. `POST /api/show` goes to the pool that serves the model, never counts as a model switch, and gets a minimal answer from a backend without that endpoint.
4. Model given, no enabled service serves it: 404 with `served_patterns`.
5. Remote caller and model not in `remote_model_allowlist`: 403.
6. Pool cooldown: another model than the resident one requested before `switch_interval_hours` elapsed: 429 with `Retry-After`.
7. Forward to the pool's port (streaming passthrough, unchanged path and headers). Pool unreachable: 502.

## Catalog: `GET /proxy/model-status`
Existing keys are unchanged. When routing is active the response adds:
```json
{"pools": [{"name": "pool-b", "serves": ["model-b:*"], "gpu_ids": [4,5,6], "switchable": true,
            "current_model": "model-b:27b", "switch_allowed_in_seconds": 13000, "in_flight": 1, "slots": 3}],
 "paused_models": ["old-model:q4"],
 "tiers": {"general": {"pools": ["pool-a", "pool-b"]}}}
```
`current_model` is what the gateway last routed to a switchable pool (in memory; empty after a gateway restart). `in_flight` counts requests currently being proxied to that pool. `slots` is the number of requests the backend serves in parallel (config key `slots`, default 1, set it to the server's `-np`); `slots - in_flight` is the free capacity a router can fill. Clients (routers, agents) should use this to pick a model, to avoid asking a non-switchable pool to switch, to skip paused models, and to prefer the less busy of two similar pools.

## Waiting and busy state
The gateway has no queue of its own. Waiting happens in each pool's Ollama queue (`OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_QUEUE`); a full queue is Ollama's own 503, passed through. Concurrency therefore equals the number of pools, one request per pool at a time with `NUM_PARALLEL=1`.

## Failure modes and rollback
- A pool down: requests for its models get 502; other pools are unaffected; merged lists omit it.
- Wrong or missing `serves` entry: the model gets 404 (never silently sent to the wrong pool).
- Rollback is configuration only: remove the `serves` keys (and `paused_models`) and restart the monitor; behaviour returns to the single-upstream gateway.

## Tests
`tests/test_pool_routing.py` covers matching, pause, cooldown, catalog and list merge. End to end: run an isolated copy of the app on a spare port with fake upstreams (see the test file for the routing cases to replay).
