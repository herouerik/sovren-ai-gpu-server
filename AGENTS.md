# AGENTS.md: orientation for coding agents

- What this is: a FastAPI monitor and Ollama gateway for a GPU server. `README.md` is the human entry point.
- Multi-pool routing (one exposed port, several Ollama services): `docs/multi-pool-routing.md`; code in `src/pool_routing.py` (pure logic) and `ollama_gateway()` / `/proxy/model-status` in `src/main.py`; config keys in `src/config.py` (`OllamaServiceConfig.serves/pinned/switch_interval_hours`, `AccessControlConfig.paused_models`).
- Invariants: without any `serves` list the gateway behaves exactly as the single-upstream version; routing logic stays in `src/pool_routing.py` (no I/O there); an unmatched model is a 404, never a guess; a paused model never reaches a pool.
- `config.yaml` is the host's real topology and is gitignored; never commit it, and keep model names and ports of a real deployment out of tests, docs and examples (use neutral names like `model-a`).
- Tests: `python -m pytest -q tests` (UI/API integration tests skip when nothing listens on :8082).
- Tier aliases (`access_control.tiers`) let clients avoid hardcoding model tags: resolution is `pool_routing.resolve_tier`, applied first in `ollama_gateway()`; the allowlist is checked against the requested (alias) name.
