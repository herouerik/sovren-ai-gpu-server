"""Model-to-pool routing for the Ollama gateway: which service serves a model, which models are paused,
and the per-pool model-switch cooldown. Pure logic, no I/O, so it can be tested without the app."""
import asyncio
import time
from fnmatch import fnmatchcase
from typing import Any, Dict, List, Optional

from src.config import OllamaServiceConfig


def routing_enabled(services: List[OllamaServiceConfig]) -> bool:
    return any(s.enabled and s.serves for s in services)


def _matches(patterns: List[str], model: str) -> bool:
    return any(fnmatchcase(model, p) for p in patterns)


def service_for_model(services: List[OllamaServiceConfig], model: str) -> Optional[OllamaServiceConfig]:
    return next((s for s in services if s.enabled and _matches(s.serves, model)), None)


def concrete_model(svc: OllamaServiceConfig) -> str:
    """The model name a tier alias is rewritten to for this service: its first exact `serves` entry, else its `model`."""
    return next((p for p in svc.serves if not any(ch in p for ch in "*?[")), svc.model)


def resolve_tier(tiers: Dict[str, List[str]], name: str, services: List[OllamaServiceConfig],
                 in_flight: Dict[str, int]) -> Optional[tuple]:
    """A tier alias names a list of services. Returns (service, concrete model) for the least busy enabled one
    (ties keep the order of the list), or None when `name` is not a tier or no listed service is enabled."""
    if name not in tiers:
        return None
    by_name = {s.name: s for s in services if s.enabled and s.serves}
    candidates = [by_name[n] for n in tiers[name] if n in by_name]
    if not candidates:
        return None
    svc = min(candidates, key=lambda s: in_flight.get(s.name, 0))
    return svc, concrete_model(svc)


def is_paused(paused_models: List[str], model: str) -> bool:
    return _matches(paused_models, model)


def is_allowed(allowlist: List[str], model: str) -> bool:
    """remote_model_allowlist entries are exact names or fnmatch patterns."""
    return _matches(allowlist, model)


class PoolSwitchState:
    """Tracks the model resident in each switchable pool and enforces its own cooldown.
    State is in-process only: a gateway restart means the next request is a free switch,
    the same rule the single global throttle always had."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._state: Dict[str, Dict[str, Any]] = {}

    def current_model(self, pool: str) -> Optional[str]:
        return self._state.get(pool, {}).get("current_model")

    def seconds_until_switch(self, svc: OllamaServiceConfig, now: Optional[float] = None) -> int:
        st = self._state.get(svc.name)
        if svc.pinned or svc.switch_interval_hours <= 0 or not st:
            return 0
        now = time.time() if now is None else now
        return max(0, int(svc.switch_interval_hours * 3600 - (now - st["last_switch_at"])))

    async def check(self, svc: OllamaServiceConfig, model: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """None = allowed (state updated). A dict = blocked by the pool's cooldown."""
        if svc.pinned or svc.switch_interval_hours <= 0:
            return None
        now = time.time() if now is None else now
        async with self._lock:
            st = self._state.get(svc.name)
            if st is None or st["current_model"] == model:
                if st is None:
                    self._state[svc.name] = {"current_model": model, "last_switch_at": now}
                return None
            wait = svc.switch_interval_hours * 3600 - (now - st["last_switch_at"])
            if wait > 0:
                return {"pool": svc.name, "current_model": st["current_model"],
                        "requested_model": model, "retry_after_seconds": int(wait)}
            self._state[svc.name] = {"current_model": model, "last_switch_at": now}
            return None


def catalog(services: List[OllamaServiceConfig], paused_models: List[str], state: PoolSwitchState,
            now: Optional[float] = None, in_flight: Optional[Dict[str, int]] = None,
            tiers: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    pools = []
    for s in services:
        if not s.enabled or not s.serves:
            continue
        pools.append({
            "name": s.name, "serves": s.serves, "gpu_ids": s.gpu_ids,
            "switchable": (not s.pinned) and s.switch_interval_hours > 0,
            "current_model": state.current_model(s.name),
            "switch_allowed_in_seconds": state.seconds_until_switch(s, now),
            "in_flight": (in_flight or {}).get(s.name, 0),
            "slots": s.slots,
        })
    out: Dict[str, Any] = {"pools": pools, "paused_models": paused_models}
    if tiers:
        out["tiers"] = {n: {"pools": [p for p in members if p in {s.name for s in services if s.enabled and s.serves}]}
                        for n, members in tiers.items()}
    return out


def merge_model_lists(per_pool: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge /api/tags or /api/ps answers from several pools; every entry is tagged with its pool."""
    models: List[Dict[str, Any]] = []
    for pool, body in per_pool.items():
        for m in (body or {}).get("models", []):
            models.append({**m, "pool": pool})
    return {"models": models}


_NO_DATE = "1970-01-01T00:00:00Z"


def advertised_models(services: List[OllamaServiceConfig], paused_models: List[str],
                      per_pool_tags: Dict[str, Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Only what a request can actually reach, in /api/tags shape. A backend with its own tag list contributes the
    entries that route back to it; a backend without one (None) contributes its concrete model name."""
    out: List[Dict[str, Any]] = []
    for s in services:
        if not s.enabled or not s.serves:
            continue
        body = per_pool_tags.get(s.name)
        if body is None:
            name = concrete_model(s)
            entries = [{"name": name, "model": name, "modified_at": _NO_DATE, "size": 0, "digest": "", "details": {}}]
        else:
            entries = body.get("models", [])
        for m in entries:
            name = m.get("name", "")
            if service_for_model(services, name) is s and not is_paused(paused_models, name):
                out.append({**m, "pool": s.name})
    return out


def openai_model_list(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"object": "list", "data": [{"id": m["name"], "object": "model", "created": 0, "owned_by": m["pool"]}
                                       for m in models]}


def minimal_show(svc: OllamaServiceConfig) -> Dict[str, Any]:
    """/api/show answer for a backend that has no such endpoint."""
    return {"details": {}, "model_info": {}, "capabilities": ["completion", "tools"], "pool": svc.name}


def mirror_service_name(services: List[OllamaServiceConfig], model: Optional[str], header_name: str) -> str:
    """Which service a mirrored prompt belongs to. Without routing the proxy's header is right."""
    if not routing_enabled(services):
        return header_name
    svc = service_for_model(services, model) if model else None
    return svc.name if svc else "unrouted"
