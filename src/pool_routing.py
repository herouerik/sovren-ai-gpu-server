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
            now: Optional[float] = None, in_flight: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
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
        })
    return {"pools": pools, "paused_models": paused_models}


def merge_model_lists(per_pool: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge /api/tags or /api/ps answers from several pools; every entry is tagged with its pool."""
    models: List[Dict[str, Any]] = []
    for pool, body in per_pool.items():
        for m in (body or {}).get("models", []):
            models.append({**m, "pool": pool})
    return {"models": models}
