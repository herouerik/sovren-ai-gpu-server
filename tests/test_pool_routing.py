import asyncio

from src import pool_routing as pr
from src.config import OllamaServiceConfig


def svc(name, port, serves, **kw):
    return OllamaServiceConfig(name=name, port=port, gpu_ids=[0], model="m", serves=serves, **kw)


POOLS = [
    svc("a", 1, ["alpha*"], pinned=True),
    svc("b", 2, ["beta:*", "gamma*"], switch_interval_hours=4),
    svc("off", 3, ["gone*"], enabled=False),
    svc("legacy", 4, []),
]


def run(coro):
    return asyncio.run(coro)


def test_routing_enabled_only_with_serves():
    assert pr.routing_enabled(POOLS)
    assert not pr.routing_enabled([svc("x", 1, [])])
    assert not pr.routing_enabled([svc("x", 1, ["m*"], enabled=False)])


def test_service_for_model_matches_globs_and_skips_disabled():
    assert pr.service_for_model(POOLS, "alpha-preview").name == "a"
    assert pr.service_for_model(POOLS, "beta:27b").name == "b"
    assert pr.service_for_model(POOLS, "gamma:latest").name == "b"
    assert pr.service_for_model(POOLS, "gone-model") is None
    assert pr.service_for_model(POOLS, "unknown") is None


def test_is_paused():
    assert pr.is_paused(["big-model:q4"], "big-model:q4")
    assert not pr.is_paused(["big-model:q4"], "beta:27b")
    assert not pr.is_paused([], "anything")


def test_switch_first_request_then_same_model_then_cooldown_then_allowed():
    st = pr.PoolSwitchState()
    b = POOLS[1]
    assert run(st.check(b, "beta:27b", now=1000)) is None
    assert run(st.check(b, "beta:27b", now=1100)) is None
    blocked = run(st.check(b, "gamma", now=2000))
    assert blocked["current_model"] == "beta:27b" and blocked["retry_after_seconds"] == 4 * 3600 - 1000
    assert st.current_model("b") == "beta:27b"
    assert run(st.check(b, "gamma", now=1000 + 4 * 3600)) is None
    assert st.current_model("b") == "gamma"


def test_pinned_and_zero_interval_never_throttle():
    st = pr.PoolSwitchState()
    assert run(st.check(POOLS[0], "alpha", now=1)) is None
    assert run(st.check(POOLS[0], "alpha-other", now=2)) is None
    free = svc("f", 9, ["x*"])
    assert run(st.check(free, "x1", now=1)) is None and run(st.check(free, "x2", now=2)) is None


def test_pools_have_independent_cooldowns():
    st = pr.PoolSwitchState()
    b2 = svc("b2", 5, ["z*"], switch_interval_hours=4)
    run(st.check(POOLS[1], "beta:27b", now=0))
    assert run(st.check(b2, "z1", now=1)) is None
    assert run(st.check(POOLS[1], "gammax", now=2))["pool"] == "b"


def test_catalog_lists_enabled_serving_pools_with_switch_state():
    st = pr.PoolSwitchState()
    run(st.check(POOLS[1], "beta:27b", now=1000))
    cat = pr.catalog(POOLS, ["p*"], st, now=1000 + 3600, in_flight={"b": 2})
    names = [p["name"] for p in cat["pools"]]
    assert names == ["a", "b"]
    a, b = cat["pools"]
    assert a["switchable"] is False and a["switch_allowed_in_seconds"] == 0 and a["in_flight"] == 0 and b["in_flight"] == 2
    assert b["switchable"] is True and b["current_model"] == "beta:27b" and b["switch_allowed_in_seconds"] == 3 * 3600
    assert cat["paused_models"] == ["p*"]


def test_merge_model_lists_tags_each_entry_with_its_pool():
    merged = pr.merge_model_lists({"a": {"models": [{"name": "alpha"}]}, "b": {"models": [{"name": "q"}]}, "c": {}})
    assert merged == {"models": [{"name": "alpha", "pool": "a"}, {"name": "q", "pool": "b"}]}


def test_allowlist_accepts_exact_names_and_patterns():
    assert pr.is_allowed(["alpha:7b", "beta*"], "alpha:7b")
    assert pr.is_allowed(["alpha:7b", "beta*"], "beta:27b")
    assert not pr.is_allowed(["alpha:7b", "beta*"], "alpha:70b")
    assert not pr.is_allowed([], "alpha:7b")


def test_gateway_logs_requests_defaults_off():
    assert svc("x", 1, ["a*"]).gateway_logs_requests is False
    assert svc("x", 1, ["a*"], gateway_logs_requests=True).gateway_logs_requests is True


TIERS = {"big": ["a", "b"], "small": ["c"], "ghost": ["off", "legacy"]}


def test_resolve_tier_picks_the_least_busy_enabled_pool():
    pools = POOLS + [svc("c", 3, ["tiny:1b"])]
    assert pr.resolve_tier(TIERS, "big", pools, {"a": 2, "b": 0})[0].name == "b"
    assert pr.resolve_tier(TIERS, "big", pools, {"a": 0, "b": 0})[0].name == "a"
    assert pr.resolve_tier(TIERS, "small", pools, {}) [1] == "tiny:1b"


def test_resolve_tier_rewrites_to_the_exact_serves_name_else_the_service_model():
    assert pr.concrete_model(svc("x", 1, ["beta:*", "beta:27b"])) == "beta:27b"
    assert pr.concrete_model(OllamaServiceConfig(name="y", port=1, gpu_ids=[0], model="alpha-file.gguf", serves=["alpha*"])) == "alpha-file.gguf"


def test_resolve_tier_ignores_unknown_names_and_disabled_or_unrouted_members():
    assert pr.resolve_tier(TIERS, "nonsense", POOLS, {}) is None
    assert pr.resolve_tier(TIERS, "ghost", POOLS, {}) is None


def test_catalog_lists_tiers_with_enabled_member_pools_only():
    cat = pr.catalog(POOLS, [], pr.PoolSwitchState(), tiers={"mixed": ["a", "off", "legacy"]})
    assert cat["tiers"] == {"mixed": {"pools": ["a"]}}


def test_catalog_publishes_slots():
    cat = pr.catalog([svc("a3", 1, ["m*"]).model_copy(update={"slots": 3})], [], pr.PoolSwitchState())
    assert cat["pools"][0]["slots"] == 3


def test_advertised_models_lists_only_reachable_names():
    tags = {"a": None, "b": {"models": [{"name": "beta:27b"}, {"name": "big:q4"}, {"name": "alpha-x"}, {"name": "gamma"}]}}
    pools = [svc("a", 1, ["alpha", "alpha*"]), POOLS[1]]
    got = pr.advertised_models(pools, ["gamma"], tags)
    assert [(m["name"], m["pool"]) for m in got] == [("alpha", "a"), ("beta:27b", "b")]
    assert pr.openai_model_list(got)["data"][0] == {"id": "alpha", "object": "model", "created": 0, "owned_by": "a"}


def test_advertised_models_skips_unreachable_backend():
    assert pr.advertised_models(POOLS[:1], [], {"a": {}}) == []


def test_llama_server_resident_names_and_context():
    from types import SimpleNamespace
    from src.collectors import llama_server_resident

    svc = SimpleNamespace(serves=["small", "small-*"], model="small.gguf")
    props = {"model_alias": "/m/x.gguf", "model_path": "/m/x.gguf",
             "default_generation_settings": {"n_ctx": 4096}}
    assert llama_server_resident(svc, props) == {"name": "small", "model": "small", "context_length": 4096}
    assert llama_server_resident(svc, {**props, "model_alias": "other"})["name"] == "other"


def test_mirror_service_name_follows_the_model_not_the_header():
    from types import SimpleNamespace
    from src.pool_routing import mirror_service_name

    a = SimpleNamespace(name="a", enabled=True, serves=["big*"])
    b = SimpleNamespace(name="b", enabled=True, serves=["small"])
    assert mirror_service_name([a, b], "small", "old") == "b"
    assert mirror_service_name([a, b], "nope", "old") == "unrouted"
    assert mirror_service_name([SimpleNamespace(name="x", enabled=True, serves=[])], "small", "old") == "old"
