"""Unit tests for Router worker management, routing logic, and proxy behavior."""

import asyncio
import importlib.util
import json
import threading
from collections import Counter
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import pytest
from fastapi import status
from omegaconf import OmegaConf

from coda.agentflow.router.router import (
    WORKER_TYPE_REGULAR,
    Router,
    WorkerSlot,
)
from coda.agentflow.trajectory_store import Trajectory, TrajectoryStore
from coda.agentflow.utils import build_request_id


def _has_sglang_template_detection() -> bool:
    """coda.agentflow.router.parser needs sglang.srt.parser.template_detection.

    That module only exists in the sglang build the project's Dockerfile pins
    (lmsysorg/sglang:v0.5.16); on other versions the parser middleware cannot be
    imported at all, so the middleware-backed proxy tests must skip.
    """
    try:
        return importlib.util.find_spec("sglang.srt.parser.template_detection") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


requires_parser_middleware = pytest.mark.skipif(
    not _has_sglang_template_detection(),
    reason="sglang.srt.parser.template_detection is unavailable in this sglang build",
)


def slot(worker_url: str, dp_rank: int = 0) -> WorkerSlot:
    """Shorthand for a routing slot (worker + attention-DP group)."""
    return WorkerSlot(worker_url, dp_rank)


def counts_of(router: Router, worker_type: str = WORKER_TYPE_REGULAR) -> dict[WorkerSlot, int]:
    """The in-flight pool of one worker_type.

    In-flight counts are keyed by worker_type (one independent pool per type), so a
    test that pokes the pool directly also has to announce the type — otherwise the
    router has nothing to fan out to.
    """
    router.worker_dp_size.setdefault(worker_type, {})
    return router.slot_request_counts.setdefault(worker_type, {})


def select_one(
    router: Router, request_id: str, worker_type: str = WORKER_TYPE_REGULAR
) -> WorkerSlot:
    """Pick slots for a request and return the one for a single-type topology."""
    return router._select_slots(request_id)[worker_type]


def finish_one(
    router: Router, chosen: WorkerSlot, worker_type: str = WORKER_TYPE_REGULAR
) -> None:
    """Release one slot of a single-type topology."""
    router._finish_slot({worker_type: chosen})


def register(
    router: Router, worker_url: str, in_flight: int = 0, worker_type: str = WORKER_TYPE_REGULAR
) -> None:
    """Register a single-DP-group worker with ``in_flight`` requests, as /add_worker would."""
    router.worker_dp_size.setdefault(worker_type, {})[worker_url] = 1
    router.slot_request_counts.setdefault(worker_type, {})[slot(worker_url)] = in_flight


def make_store(*specs: tuple[str, int]) -> TrajectoryStore:
    """Create a TrajectoryStore pre-populated with minimal trajectories."""
    store = TrajectoryStore()
    for tid, aid in specs:
        store.add(tid, Trajectory(trajectory_id=tid, prompt_id="p0", attempt_id=aid))
    return store


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

ROUTER_BASE_CONFIG = {
    "ip": "0.0.0.0",
    "port": None,
    "proxy_timeout_seconds": 600.0,
    "abort_timeout_seconds": 600.0,
    "accumulate_reasoning": False,
    "rollout_worker_load_threshold": {"regular": 4},
    "max_connections": 512,
    "agent_server_keepalive_seconds": 30,
    "rollout_client_keepalive_seconds": 10,
    "middleware": {},
}


def make_router(*, middleware_kwargs: dict | None = None, **kwargs) -> Router:
    """Create a bare Router without middleware for core routing tests."""
    config = dict(ROUTER_BASE_CONFIG)
    config.update(kwargs)
    return Router(config=OmegaConf.create(config), middleware_kwargs=middleware_kwargs)


def make_client(router: Router, upstream_body: dict | None = None) -> httpx.AsyncClient:
    """Create an in-process HTTP client for the Router ASGI app.

    Args:
        router: The router instance.
        upstream_body: Optional dict to inject as request.state.upstream_body.
                       If provided, wraps the ASGI app to simulate parser middleware behavior.
    """
    if upstream_body is not None:
        import json

        class InjectBodyMiddleware:
            """Middleware that injects upstream_body into request.state."""

            def __init__(self, app, body_bytes: bytes):
                self.app = app
                self.body_bytes = body_bytes

            async def __call__(self, scope, receive, send):
                if scope["type"] == "http":
                    # Ensure state dict exists
                    if "state" not in scope:
                        scope["state"] = {}
                    # Set upstream_body before any request body is read
                    scope["state"]["upstream_body"] = self.body_bytes
                return await self.app(scope, receive, send)

        body_bytes = json.dumps(upstream_body).encode("utf-8")
        app_with_middleware = InjectBodyMiddleware(router.app, body_bytes)
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_with_middleware),
            base_url="http://testserver",
        )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=router.app),
        base_url="http://testserver",
    )


def make_proxy_router(trajectory_store: TrajectoryStore | None = None) -> Router:
    """Create a Router configured like the session-scoped chat route expects."""
    return make_router(
        middleware={"parser": None},
        middleware_kwargs={
            "trajectory_store": trajectory_store or TrajectoryStore(),
            "tokenizer_manager": FakeTokenizerManager(),
            "config": OmegaConf.create({
                "trainer": {"temperature": 1.0},
                "rollout": {
                    "eval": {"temperature": None},
                },
            }),
            "accumulate_reasoning": False,
            # Keyed by Trajectory.ds_index, which defaults to 0.
            "ds_configs": {0: OmegaConf.create({"max_response_len_per_trajectory": 1024})},
        },
    )


@asynccontextmanager
async def proxy_client(router: Router, *, upstream_body: dict, **request_kwargs):
    """Yield ``(asgi_client, generate_request_mock)`` for proxy forwarding tests.

    Replaces the router's pooled aiohttp session. The mock is called with
    ``method``/``url``/``headers``/``content`` and returns a response exposing
    ``status_code``, ``headers`` and ``aread()``. The real aiohttp transport is
    covered by ``TestAiohttpUpstream``.

    Args:
        router: The router under test.
        upstream_body: Body injected as ``request.state.upstream_body``.
        request_kwargs: Forwarded to the ``AsyncMock`` standing in for the
            upstream request (e.g. ``return_value`` or ``side_effect``).
    """
    request_mock = AsyncMock(**request_kwargs)

    @asynccontextmanager
    async def fake_request(method, url, *, headers, data):
        resp = await request_mock(method=method, url=url, headers=headers, content=data)
        yield MagicMock(read=resp.aread, status=resp.status_code, headers=resp.headers)

    session = MagicMock(request=fake_request)
    async with make_client(router, upstream_body=upstream_body) as client:
        with patch.object(router, "_get_generate_session", return_value=session):
            yield client, request_mock


# ---------------------------------------------------------------------------
# Worker management
# ---------------------------------------------------------------------------


class TestWorkerManagement:
    """Tests for add/remove/list worker management endpoints."""

    @pytest.mark.asyncio
    async def test_add_worker(self):
        """Add worker returns 200 and worker appears in active list."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.post(
                "/add_worker", json={"worker_url": "http://worker1:8888"}
            )
            workers = await client.get("/list_workers")
        assert result.status_code == status.HTTP_200_OK
        assert result.json() == {
            "status": "success",
            "worker": "http://worker1:8888",
            "worker_type": "regular",
        }
        assert workers.status_code == status.HTTP_200_OK
        assert "http://worker1:8888" in workers.json()["workers"]
        assert workers.json()["worker_meta"]["http://worker1:8888"] == {
            "worker_type": "regular",
            "dp_size": 1,
            "bootstrap_port": None,
        }

    @pytest.mark.asyncio
    async def test_add_worker_missing_url_returns_422(self):
        """Add worker returns 422 when worker_url is missing (Pydantic validation)."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.post("/add_worker", json={})

        # Pydantic validates required field, returns 422
        assert result.status_code == 422

    @pytest.mark.asyncio
    async def test_add_worker_invalid_json_returns_422(self):
        """Add worker returns 422 when the request body is invalid JSON."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.post(
                "/add_worker",
                content=b"{",
                headers={"content-type": "application/json"},
            )

        # FastAPI/Pydantic returns 422 for invalid JSON that fails validation
        assert result.status_code == 422

    @pytest.mark.asyncio
    async def test_add_worker_duplicate_replaces(self):
        """Re-adding a known URL replaces it instead of duplicating it."""
        router = make_router()
        async with make_client(router) as client:
            first = await client.post(
                "/add_worker", json={"worker_url": "http://worker1:8888"}
            )
            second = await client.post(
                "/add_worker", json={"worker_url": "http://worker1:8888"}
            )
            workers = await client.get("/list_workers")

        assert first.status_code == status.HTTP_200_OK
        assert second.status_code == status.HTTP_200_OK
        assert workers.json()["workers"].count("http://worker1:8888") == 1

    @pytest.mark.asyncio
    async def test_add_worker_after_remove_registers_again(self):
        """A restarted engine on a removed engine's host:port is routable again."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888", "dp_size": 2})
            await client.post("/remove_worker", json={"worker_url": "http://w1:8888"})
            result = await client.post("/add_worker", json={"worker_url": "http://w1:8888"})
            workers = await client.get("/list_workers")

        assert result.status_code == status.HTTP_200_OK
        body = workers.json()
        assert body["workers"] == ["http://w1:8888"]
        assert body["slot_load_stats"] == {"http://w1:8888": [0]}

    @pytest.mark.asyncio
    async def test_list_workers_empty_on_new_router(self):
        """List workers returns empty lists for a freshly created router."""
        router = make_router()
        async with make_client(router) as client:
            workers = await client.get("/list_workers")

        assert workers.status_code == status.HTTP_200_OK
        body = workers.json()
        assert body["workers"] == []
        assert body["load_stats"] == {}

    @pytest.mark.asyncio
    async def test_remove_worker_drops_it(self):
        """Remove worker drops the worker and all its slots from the routing pool."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://worker1:8888", "dp_size": 2})
            await client.post("/add_worker", json={"worker_url": "http://worker2:8888"})
            result = await client.post(
                "/remove_worker", json={"worker_url": "http://worker1:8888"}
            )
            workers = await client.get("/list_workers")

        assert result.status_code == status.HTTP_200_OK
        assert result.json()["status"] == "success"
        assert workers.json()["workers"] == ["http://worker2:8888"]
        assert router._worker_type_of("http://worker1:8888") is None
        assert list(counts_of(router)) == [slot("http://worker2:8888")]

    @pytest.mark.asyncio
    async def test_remove_worker_missing_url_returns_422(self):
        """Remove worker returns 422 when worker_url is missing (Pydantic validation)."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.post("/remove_worker", json={})

        assert result.status_code == 422

    @pytest.mark.asyncio
    async def test_remove_nonexistent_returns_404(self):
        """Removing a worker that was never registered returns 404."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.post(
                "/remove_worker", json={"worker_url": "http://notexist:8888"}
            )

        assert result.status_code == status.HTTP_404_NOT_FOUND
        assert result.json()["error"] == "Worker not found"

    @pytest.mark.asyncio
    async def test_remove_twice_returns_404(self):
        """Removing an already removed worker returns 404, which the callers treat as done."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888"})
            _ = await client.post("/remove_worker", json={"worker_url": "http://w1:8888"})
            result = await client.post(
                "/remove_worker", json={"worker_url": "http://w1:8888"}
            )

        assert result.status_code == status.HTTP_404_NOT_FOUND
        assert result.json()["error"] == "Worker not found"

    @pytest.mark.asyncio
    async def test_remove_keeps_session_routing(self):
        """Removing a worker does not proactively delete existing sticky sessions."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888"})
            router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
            router.session_id_to_slots[build_request_id("traj-002", 0)] = {"regular": slot("http://w1:8888")}
            await client.post("/remove_worker", json={"worker_url": "http://w1:8888"})

        assert router.session_id_to_slots[build_request_id("traj-001", 0)]["regular"] == slot("http://w1:8888")
        assert router.session_id_to_slots[build_request_id("traj-002", 0)]["regular"] == slot("http://w1:8888")

    @pytest.mark.asyncio
    async def test_remove_preserves_other_sessions(self):
        """Removing worker A does not affect sticky sessions bound to worker B."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888"})
            await client.post("/add_worker", json={"worker_url": "http://w2:8888"})
            router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
            router.session_id_to_slots[build_request_id("traj-002", 0)] = {"regular": slot("http://w2:8888")}
            await client.post("/remove_worker", json={"worker_url": "http://w1:8888"})

        assert router.session_id_to_slots[build_request_id("traj-001", 0)]["regular"] == slot("http://w1:8888")
        assert router.session_id_to_slots[build_request_id("traj-002", 0)]["regular"] == slot("http://w2:8888")

    @pytest.mark.asyncio
    async def test_release_session_removes_one_mapping(self):
        """Releasing one attempt deletes only that sticky binding and returns ids."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888"})
            router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
            router.session_id_to_slots[build_request_id("traj-001", 1)] = {"regular": slot("http://w1:8888")}
            result = await client.delete("/release_session/traj-001/0")

        assert result.status_code == status.HTTP_200_OK
        assert result.json() == {
            "status": "success",
            "trajectory_id": "traj-001",
            "attempt_id": 0,
        }
        assert build_request_id("traj-001", 0) not in router.session_id_to_slots
        assert router.session_id_to_slots[build_request_id("traj-001", 1)]["regular"] == slot("http://w1:8888")

    @pytest.mark.asyncio
    async def test_release_session_not_found_returns_404(self):
        """Releasing an unknown attempt returns 404."""
        router = make_router()
        async with make_client(router) as client:
            result = await client.delete("/release_session/traj-404/7")

        assert result.status_code == status.HTTP_404_NOT_FOUND
        body = result.json()
        assert body["error"] == "No sticky session found"
        assert body["trajectory_id"] == "traj-404"
        assert body["attempt_id"] == 7

    @pytest.mark.asyncio
    async def test_abort_session_aborts_worker_request_and_clears_session(self, monkeypatch):
        """Aborting one attempt sends its rid to the pinned worker and clears sticky routing."""
        monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-admin-key")
        router = make_router()
        request_id = build_request_id("traj-001", 0)
        router.session_id_to_slots[request_id] = {"regular": slot("http://w1:8888")}
        router._control_client.post = AsyncMock(return_value=httpx.Response(200, json={}))

        async with make_client(router) as client:
            result = await client.post("/abort_session/traj-001/0")

        assert result.status_code == status.HTTP_200_OK
        assert result.json() == {
            "status": "success",
            "trajectory_id": "traj-001",
            "attempt_id": 0,
            "aborted": ["http://w1:8888"],
        }
        router._control_client.post.assert_awaited_once_with(
            "http://w1:8888/abort_request",
            json={"rid": request_id, "abort_all": False},
            headers={"Authorization": "Bearer test-admin-key"},
        )
        assert request_id not in router.session_id_to_slots

    @pytest.mark.asyncio
    async def test_abort_session_not_found_returns_404(self):
        """Aborting an unknown attempt returns 404 and does not contact workers."""
        router = make_router()
        router._control_client.post = AsyncMock()

        async with make_client(router) as client:
            result = await client.post("/abort_session/traj-404/7")

        assert result.status_code == status.HTTP_404_NOT_FOUND
        body = result.json()
        assert body["error"] == "No active session found"
        assert body["trajectory_id"] == "traj-404"
        assert body["attempt_id"] == 7
        router._control_client.post.assert_not_called()


class TestAbortAllWorkers:
    """Tests for aborting every active worker."""

    @pytest.mark.asyncio
    async def test_abort_all_success_clears_sessions_and_counts(self):
        """Successful abort-all clears sticky sessions and in-flight counts."""
        router = make_router()
        register(router, "http://w1:8888", in_flight=2)
        register(router, "http://w2:8888", in_flight=1)
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        router.session_id_to_slots[build_request_id("traj-002", 0)] = {"regular": slot("http://w2:8888")}
        router._control_client.post = AsyncMock(
            side_effect=[httpx.Response(200, json={}), httpx.Response(200, json={})]
        )

        async with make_client(router) as client:
            result = await client.post("/abort_all_workers")

        assert result.status_code == status.HTTP_200_OK
        assert result.json() == {
            "status": "success",
            "workers_aborted": 2,
            "sessions_cleared": 2,
        }
        assert router.session_id_to_slots == {}
        assert counts_of(router) == {slot("http://w1:8888"): 0, slot("http://w2:8888"): 0}

    @pytest.mark.asyncio
    async def test_abort_all_http_failure_preserves_sessions_and_counts(self):
        """A non-2xx worker response fails abort-all without clearing router state."""
        router = make_router()
        register(router, "http://w1:8888", in_flight=2)
        register(router, "http://w2:8888", in_flight=1)
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        router._control_client.post = AsyncMock(
            side_effect=[
                httpx.Response(200, json={}),
                httpx.Response(500, text="busy"),
                httpx.Response(500, text="busy"),
                httpx.Response(500, text="busy"),
            ]
        )

        async with make_client(router) as client:
            result = await client.post("/abort_all_workers")

        assert result.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = result.json()
        assert body["status"] == "failed"
        assert body["workers_aborted"] == 1
        assert body["sessions_cleared"] == 0
        assert body["failed_workers"] == [
            {"worker": "http://w2:8888", "status_code": 500, "error": "busy"}
        ]
        assert router.session_id_to_slots == {
            build_request_id("traj-001", 0): {"regular": slot("http://w1:8888")}
        }
        assert counts_of(router) == {slot("http://w1:8888"): 2, slot("http://w2:8888"): 1}

    @pytest.mark.asyncio
    async def test_abort_all_request_exception_preserves_sessions_and_counts(self):
        """A worker request exception fails abort-all without clearing router state."""
        router = make_router()
        register(router, "http://w1:8888", in_flight=2)
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        router._control_client.post = AsyncMock(side_effect=httpx.ConnectError("unreachable"))

        async with make_client(router) as client:
            result = await client.post("/abort_all_workers")

        assert result.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        body = result.json()
        assert body["status"] == "failed"
        assert body["workers_aborted"] == 0
        assert body["sessions_cleared"] == 0
        assert body["failed_workers"] == [
            {"worker": "http://w1:8888", "error": "unreachable"}
        ]
        assert router.session_id_to_slots == {
            build_request_id("traj-001", 0): {"regular": slot("http://w1:8888")}
        }
        assert counts_of(router) == {slot("http://w1:8888"): 2}


# ---------------------------------------------------------------------------
# ParserMiddleware inflight tracking
# ---------------------------------------------------------------------------


class TestWaitInflightRequestsComplete:
    """Tests for waiting on in-flight ParserMiddleware requests."""

    @pytest.mark.asyncio
    async def test_wait_inflight_requests_complete_waits_until_request_ends(self):
        """wait_inflight_requests_complete returns success after all tracked requests exit."""
        # A generous deadline: the endpoint must succeed because the request
        # finished, not because the timeout was racing it.
        router = make_router(abort_timeout_seconds=10.0)
        request_id = build_request_id("traj-001", 0)
        router.inflight_requests.add(request_id)

        async def end_request() -> None:
            await asyncio.sleep(0.01)
            await router.inflight_requests.delete(request_id)

        end_task = asyncio.create_task(end_request())
        async with make_client(router) as client:
            result = await client.post("/wait_inflight_requests_complete")
        await end_task

        assert result.status_code == status.HTTP_200_OK
        assert result.json() == {
            "status": "success",
            "completed": 1,
        }

    @pytest.mark.asyncio
    async def test_wait_inflight_requests_complete_times_out_with_unfinished_counts(self):
        """wait_inflight_requests_complete returns 504 if tracked requests stay active."""
        router = make_router(abort_timeout_seconds=0.2)
        request_id = build_request_id("traj-001", 0)
        router.inflight_requests.add(request_id)

        async with make_client(router) as client:
            result = await client.post("/wait_inflight_requests_complete")
        await router.inflight_requests.delete(request_id)

        assert result.status_code == status.HTTP_504_GATEWAY_TIMEOUT
        assert result.json()["status"] == "failed"
        assert result.json()["error"] == "wait inflight requests complete timeout"
        assert result.json()["unfinished"] == {request_id: 1}

# ---------------------------------------------------------------------------
# Routing selection logic
# ---------------------------------------------------------------------------


class TestRoutingLogic:
    """Tests for attempt-scoped sticky + least-loaded routing logic."""

    def _make_router_with_workers(self, workers: list[str]) -> Router:
        """Create a router with pre-registered workers (count=0 each)."""
        router = make_router()
        for w in workers:
            counts_of(router)[slot(w)] = 0
        return router

    def test_sticky_routing_pins_to_same_worker(self):
        """Sticky routing returns the pinned worker and increments its count."""
        router = self._make_router_with_workers(["http://w1:8888", "http://w2:8888"])
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}

        selected = select_one(router, build_request_id("traj-001", 0))

        assert selected == slot("http://w1:8888")
        assert counts_of(router)[slot("http://w1:8888")] == 1
        assert counts_of(router)[slot("http://w2:8888")] == 0

    def test_sticky_routing_skipped_when_worker_removed(self):
        """Sticky routing falls back to least-loaded when the pinned worker was removed."""
        router = self._make_router_with_workers(["http://w1:8888", "http://w2:8888"])
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        router._unregister_worker("http://w1:8888")

        selected = select_one(router, build_request_id("traj-001", 0))

        assert selected == slot("http://w2:8888")
        assert router.session_id_to_slots[build_request_id("traj-001", 0)]["regular"] == slot("http://w2:8888")
        assert slot("http://w1:8888") not in counts_of(router)

    def test_sticky_routing_skipped_when_pinned_dp_group_gone(self):
        """A worker re-added with fewer DP groups does not get its vanished slot back."""
        router = make_router()
        router.worker_dp_size["regular"] = {"http://w1:8888": 2}
        counts_of(router).update({slot("http://w1:8888", 0): 0, slot("http://w1:8888", 1): 0})
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888", 1)}
        router._unregister_worker("http://w1:8888")
        register(router, "http://w1:8888")

        selected = select_one(router, build_request_id("traj-001", 0))

        assert selected == slot("http://w1:8888", 0)
        assert list(counts_of(router)) == [slot("http://w1:8888", 0)]

    def test_sticky_routing_skipped_when_overloaded(self):
        """Sticky routing falls back when pinned worker exceeds the load threshold."""
        router = self._make_router_with_workers(["http://w1:8888", "http://w2:8888"])
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        counts_of(router)[slot("http://w1:8888")] = router.rollout_worker_load_threshold["regular"] + 1

        selected = select_one(router, build_request_id("traj-001", 0))

        assert selected == slot("http://w2:8888")
        assert router.session_id_to_slots[build_request_id("traj-001", 0)]["regular"] == slot("http://w2:8888")

    def test_least_loaded_worker_selected(self):
        """Without a sticky pin, the least-loaded worker is selected."""
        router = self._make_router_with_workers(["http://w1:8888", "http://w2:8888"])
        counts_of(router)[slot("http://w1:8888")] = 3
        counts_of(router)[slot("http://w2:8888")] = 1

        selected = select_one(router, build_request_id("traj-001", 0))

        assert selected == slot("http://w2:8888")

    def test_retry_attempt_uses_independent_sticky_session(self):
        """A new attempt can be rebound independently from the previous attempt."""
        router = self._make_router_with_workers(["http://w1:8888", "http://w2:8888"])
        router.session_id_to_slots[build_request_id("traj-001", 0)] = {"regular": slot("http://w1:8888")}
        counts_of(router)[slot("http://w1:8888")] = router.rollout_worker_load_threshold["regular"] + 1

        selected = select_one(router, build_request_id("traj-001", 1))

        assert selected == slot("http://w2:8888")
        assert router.session_id_to_slots[build_request_id("traj-001", 0)]["regular"] == slot("http://w1:8888")
        assert router.session_id_to_slots[build_request_id("traj-001", 1)]["regular"] == slot("http://w2:8888")

    def test_no_workers_raises_runtime_error(self):
        """_select_slots raises RuntimeError when no workers are registered."""
        router = make_router()
        with pytest.raises(RuntimeError, match="No workers registered"):
            select_one(router, build_request_id("traj-001", 0))

    def test_all_workers_removed_raises_runtime_error(self):
        """_select_slots raises RuntimeError once every worker has been removed."""
        router = self._make_router_with_workers(["http://w1:8888"])
        router._unregister_worker("http://w1:8888")
        with pytest.raises(RuntimeError, match="No workers registered"):
            select_one(router, build_request_id("traj-001", 0))

    def test_accumulate_reasoning_default_false(self):
        """accumulate_reasoning defaults to False from base config."""
        router = make_router()
        assert router.accumulate_reasoning is False

    def test_accumulate_reasoning_propagated(self):
        """accumulate_reasoning is propagated correctly from config."""
        router = make_router(accumulate_reasoning=True)
        assert router.accumulate_reasoning is True


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


class TestCountTokens:
    """The /v1/messages/count_tokens route reports stored token length directly."""

    @pytest.mark.asyncio
    async def test_count_tokens_reports_stored_token_length(self):
        store = TrajectoryStore()
        store.add(
            "req-001",
            Trajectory(
                trajectory_id="req-001",
                prompt_id="p0",
                attempt_id=0,
                tokens=list(range(1234)),
            ),
        )
        router = make_router(middleware_kwargs={"trajectory_store": store})

        async with make_client(router) as client:
            response = await client.post(
                "/req-001/0/v1/messages/count_tokens",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_200_OK
        assert response.json() == {"input_tokens": 1234}

    @pytest.mark.asyncio
    async def test_count_tokens_returns_zero_when_trajectory_missing(self):
        router = make_router(middleware_kwargs={"trajectory_store": TrajectoryStore()})

        async with make_client(router) as client:
            response = await client.post(
                "/unknown/0/v1/messages/count_tokens",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_200_OK
        assert response.json() == {"input_tokens": 0}


# ---------------------------------------------------------------------------
# Proxy and request forwarding
# ---------------------------------------------------------------------------


@requires_parser_middleware
class TestProxyForwarding:
    """Tests for proxy request forwarding to workers."""

    @pytest.mark.asyncio
    async def test_proxy_requires_parser_middleware(self):
        """Session-scoped chat route requires parser middleware to prepare upstream body."""
        router = make_router()
        async with make_client(router) as client:
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert response.json()["error"] == "Router failed to prepare upstream request"

    @pytest.mark.asyncio
    async def test_proxy_no_available_workers_returns_503(self):
        """Proxy returns 503 when no workers are registered."""
        router = make_proxy_router(make_store(("req-001", 0)))
        async with make_client(router, upstream_body={"messages": [{"role": "user", "content": "hi"}]}) as client:
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        assert response.json() == {"error": "No workers registered"}

    @pytest.mark.asyncio
    async def test_proxy_forwards_worker_4xx_unchanged(self):
        """A worker-side rejection must reach the caller with its status and body.

        The request itself is well-formed so it clears parser-middleware
        validation and actually reaches the worker; the router adds no judgement
        of its own and only relays whatever the worker decides.
        """
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_400_BAD_REQUEST
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=b'{"error": "worker rejected it"}')

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hello"}]},
            return_value=mock_response,
        ) as (client, request_mock):
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )

        request_mock.assert_awaited_once()
        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json() == {"error": "worker rejected it"}

    @pytest.mark.asyncio
    async def test_proxy_forwards_request_to_worker(self):
        """Proxy forwards the request to selected worker and returns its response."""
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(
            return_value=json.dumps(
                {
                    "text": "ok",
                    "meta_info": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "weight_version": "0",
                        "output_token_logprobs": [[-0.1, 201]],
                    },
                }
            ).encode("utf-8")
        )

        async with proxy_client(
            router,
            upstream_body={
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0.7,
            },
            return_value=mock_response,
        ) as (client, _):
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hello"}],
                    "temperature": 0.7,
                },
            )

        assert response.status_code == status.HTTP_200_OK
        # Parser middleware transforms the response to OpenAI format
        response_json = response.json()
        assert "choices" in response_json
        assert response_json["choices"][0]["message"]["content"] == "ok"
        assert counts_of(router)[slot("http://w1:8888")] == 0  # released after request

    @pytest.mark.asyncio
    async def test_proxy_sticky_routing_by_trajectory_id(self):
        """Proxy pins one trajectory/attempt pair to the selected worker."""
        router = make_proxy_router(make_store(("traj-abc", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=json.dumps({
            "text": "hi",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1,
                          "weight_version": "0", "output_token_logprobs": [[-0.1, 201]]},
        }).encode())

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            return_value=mock_response,
        ) as (client, _):
            await client.post(
                "/traj-abc/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert router.session_id_to_slots[build_request_id("traj-abc", 0)][WORKER_TYPE_REGULAR] == slot("http://w1:8888")

    @pytest.mark.asyncio
    async def test_proxy_attempts_keep_independent_sticky_sessions(self):
        """Different attempts keep independent sticky-session bindings."""
        router = make_proxy_router(make_store(("traj-abc", 0), ("traj-abc", 1)))
        counts_of(router)[slot("http://w1:8888")] = 0
        counts_of(router)[slot("http://w2:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=json.dumps({
            "text": "hi",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1,
                          "weight_version": "0", "output_token_logprobs": [[-0.1, 201]]},
        }).encode())

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            return_value=mock_response,
        ) as (client, _):
            await client.post(
                "/traj-abc/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            # Set load above threshold to force the second attempt to use a different worker
            counts_of(router)[slot("http://w1:8888")] = router.rollout_worker_load_threshold["regular"] + 1
            await client.post(
                "/traj-abc/1/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert router.session_id_to_slots[build_request_id("traj-abc", 0)][WORKER_TYPE_REGULAR] == slot("http://w1:8888")
        assert router.session_id_to_slots[build_request_id("traj-abc", 1)][WORKER_TYPE_REGULAR] == slot("http://w2:8888")

    @pytest.mark.asyncio
    async def test_proxy_increments_request_count_during_request(self):
        """Worker request count is 1 while the upstream request is in-flight."""
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0
        request_id = build_request_id("req-001", 0)

        valid_body = json.dumps({
            "text": "ok",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1,
                          "weight_version": "0", "output_token_logprobs": [[-0.1, 201]]},
        }).encode()
        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=valid_body)

        async def check_count(*args, **kwargs):
            assert counts_of(router)[slot("http://w1:8888")] == 1
            assert router.inflight_requests.get() == {request_id: 1}
            return mock_response

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            side_effect=check_count,
        ) as (client, _):
            await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert counts_of(router)[slot("http://w1:8888")] == 0  # decremented after
        assert router.inflight_requests.get() == {}

    @pytest.mark.asyncio
    async def test_proxy_admission_gate_bounds_concurrent_forwards(self):
        """proxy() never forwards more than max_connections requests at once."""
        gate = 2
        router = make_proxy_router(make_store(*[(f"req-{i}", 0) for i in range(5)]))
        counts_of(router)[slot("http://w1:8888")] = 0
        router.rollout_worker_load_threshold["regular"] = 100  # keep routing from blocking admission
        # Shrink the admission gate so saturation is reachable with a handful of requests.
        router._generate_sem = asyncio.Semaphore(gate)

        concurrent = 0
        max_concurrent = 0
        saturated = asyncio.Event()
        release = asyncio.Event()

        valid_body = json.dumps({
            "text": "ok",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1,
                          "weight_version": "0", "output_token_logprobs": [[-0.1, 201]]},
        }).encode()
        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=valid_body)

        async def blocking_request(*args, **kwargs):
            nonlocal concurrent, max_concurrent
            concurrent += 1
            max_concurrent = max(max_concurrent, concurrent)
            if concurrent >= gate:
                saturated.set()
            await release.wait()
            concurrent -= 1
            return mock_response

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            side_effect=blocking_request,
        ) as (client, _):
            tasks = [
                asyncio.create_task(client.post(
                    f"/req-{i}/0/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                ))
                for i in range(5)
            ]
            # Wait until the gate saturates, then confirm nothing slips past it.
            await asyncio.wait_for(saturated.wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            assert max_concurrent == gate
            release.set()
            responses = await asyncio.gather(*tasks)

        assert max_concurrent == gate  # never exceeded across the whole run
        assert all(r.status_code == status.HTTP_200_OK for r in responses)

    @pytest.mark.asyncio
    async def test_proxy_handles_non_json_response(self):
        """Proxy returns raw bytes for non-JSON content-type responses."""
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "text/plain"}
        mock_response.aread = AsyncMock(return_value=b"plain text response")

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            return_value=mock_response,
        ) as (client, _):
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_200_OK
        assert response.text == "plain text response"

    @pytest.mark.asyncio
    async def test_proxy_worker_5xx_is_forwarded(self):
        """Proxy forwards 5xx responses from the worker without modification.

        ``upstream_body`` must be injected: without it the router returns its own
        500 ("failed to prepare upstream request") and the assertion could not
        distinguish a forwarded 500 from a never-forwarded one.
        """
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=b'{"error": "internal"}')

        upstream_body = {
            "input_ids": [1, 2, 3],
            "rid": build_request_id("req-001", 0),
            "sampling_params": {},
        }

        async with proxy_client(
            router, upstream_body=upstream_body, return_value=mock_response
        ) as (client, request_mock):
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        request_mock.assert_awaited_once()
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert response.json() == {"error": "internal"}
        assert counts_of(router)[slot("http://w1:8888")] == 0  # count still released

    @pytest.mark.asyncio
    async def test_proxy_network_error_returns_502(self):
        """Proxy returns 502 when the upstream connection fails."""
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            side_effect=aiohttp.ClientConnectionError("Connection refused"),
        ) as (client, _):
            response = await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert counts_of(router)[slot("http://w1:8888")] == 0  # count still released

    @pytest.mark.asyncio
    async def test_proxy_targets_generate_endpoint(self):
        """Proxy always forwards chat-completions requests to the worker /generate endpoint."""
        router = make_proxy_router(make_store(("req-001", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=json.dumps({
            "text": "ok",
            "meta_info": {"prompt_tokens": 3, "completion_tokens": 1,
                          "weight_version": "0", "output_token_logprobs": [[-0.1, 201]]},
        }).encode())

        async with proxy_client(
            router,
            upstream_body={"messages": [{"role": "user", "content": "hi"}]},
            return_value=mock_response,
        ) as (client, request_mock):
            await client.post(
                "/req-001/0/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

        assert request_mock.await_args is not None
        assert request_mock.await_args.kwargs["url"] == "http://w1:8888/generate"


class FakeTokenizerManager:
    """Minimal tokenizer manager stub for parser-middleware integration tests."""

    def __init__(self) -> None:
        self.tokenizer = object()

    async def apply_chat_template(self, messages, *, add_generation_prompt=True, tools=None):
        return [101, 102, 103]

    async def encode(self, text):
        return [201]

    async def decode(self, token_ids, skip_special_tokens=True):
        return "decoded text"


@requires_parser_middleware
class TestChatCompletionIntegration:
    """Tests for parser middleware + proxy integration."""

    @pytest.mark.asyncio
    async def test_chat_completion_response_is_converted_to_openai_format(self):
        """The proxy hits /generate and the middleware maps the reply back to OpenAI.

        The upstream body is injected rather than produced by the middleware, so
        this covers the response direction and the endpoint rewrite only. The
        request-direction transform (messages -> input_ids, max_tokens ->
        sampling_params.max_new_tokens) is covered in test_parser.py.
        """
        router = make_proxy_router(make_store(("traj-1", 0)))
        counts_of(router)[slot("http://w1:8888")] = 0

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(
            return_value=json.dumps(
                {
                    "text": "ok",
                    "meta_info": {
                        "prompt_tokens": 3,
                        "completion_tokens": 1,
                        "weight_version": "0",
                        "output_token_logprobs": [[-0.1, 201]],
                    },
                }
            ).encode("utf-8")
        )

        upstream_body = {
            "input_ids": [101, 102, 103],
            "rid": build_request_id("traj-1", 0),
            "sampling_params": {"temperature": 0.3, "max_new_tokens": 8},
        }

        async with proxy_client(
            router, upstream_body=upstream_body, return_value=mock_response
        ) as (client, request_mock):
            response = await client.post(
                "/traj-1/0/v1/chat/completions",
                json={
                    "model": "default",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "temperature": 0.3,
                },
            )

        assert response.status_code == status.HTTP_200_OK
        response_json = response.json()
        assert response_json["choices"][0]["message"]["content"] == "ok"
        # The chat-completions path must be rewritten to the worker's /generate.
        assert request_mock.await_args.kwargs["url"] == "http://w1:8888/generate"
        forwarded = json.loads(request_mock.await_args.kwargs["content"])
        assert "messages" not in forwarded


# ---------------------------------------------------------------------------
# Worker request count management
# ---------------------------------------------------------------------------


class TestWorkerRequestCountManagement:
    """Tests for _finish_slot in-flight count tracking."""

    def test_finish_slot_clamps_at_zero(self):
        """_finish_slot does not go below zero (max(0, count-1))."""
        router = make_router()
        counts_of(router)[slot("http://w1:8888")] = 0

        finish_one(router, slot("http://w1:8888"))

        assert counts_of(router)[slot("http://w1:8888")] == 0

    def test_finish_slot_does_not_affect_other_workers(self):
        """_finish_slot only decrements the targeted worker."""
        router = make_router()
        counts_of(router)[slot("http://w1:8888")] = 2
        counts_of(router)[slot("http://w2:8888")] = 4

        finish_one(router, slot("http://w1:8888"))

        assert counts_of(router)[slot("http://w1:8888")] == 1
        assert counts_of(router)[slot("http://w2:8888")] == 4

    def test_select_and_finish_cycle(self):
        """Multiple selects followed by matching finishes returns count to 0."""
        router = make_router()
        counts_of(router)[slot("http://w1:8888")] = 0

        worker = select_one(router, build_request_id("t1", 0))
        assert worker == slot("http://w1:8888")
        select_one(router, build_request_id("t2", 0))
        select_one(router, build_request_id("t3", 0))
        assert counts_of(router)[slot("http://w1:8888")] == 3

        for _ in range(3):
            finish_one(router, slot("http://w1:8888"))
        assert counts_of(router)[slot("http://w1:8888")] == 0


# ---------------------------------------------------------------------------
# DP-attention routing
# ---------------------------------------------------------------------------


class TestDpAttentionRouting:
    """A dispatch slot is (worker, attention-DP group); the router picks routed_dp_rank."""

    @staticmethod
    def _register(router: Router, worker_url: str, dp_size: int = 1) -> None:
        """Register a worker and its DP groups, mirroring SglangEngine's /add_worker."""
        router.worker_dp_size.setdefault("regular", {})[worker_url] = dp_size
        for s in router._slots_of("regular", worker_url):
            counts_of(router)[s] = 0

    @pytest.mark.asyncio
    async def test_add_worker_registers_one_slot_per_dp_group(self):
        """A dp_size=2 worker contributes two slots and reports them in slot_load_stats."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888", "dp_size": 2})
            workers = await client.get("/list_workers")

        assert set(counts_of(router)) == {
            slot("http://w1:8888", 0),
            slot("http://w1:8888", 1),
        }
        body = workers.json()
        assert body["workers"] == ["http://w1:8888"]
        assert body["slot_load_stats"] == {"http://w1:8888": [0, 0]}

    @pytest.mark.asyncio
    async def test_add_worker_defaults_to_single_slot(self):
        """A worker without dp_size registers exactly one slot (dp_rank 0)."""
        router = make_router()
        async with make_client(router) as client:
            await client.post("/add_worker", json={"worker_url": "http://w1:8888"})

        assert set(counts_of(router)) == {slot("http://w1:8888", 0)}

    def test_select_slot_spreads_across_dp_groups(self):
        """New sessions land on the least-loaded DP group of the worker."""
        router = make_router()
        self._register(router, "http://w1:8888", dp_size=2)

        first = select_one(router, build_request_id("t1", 0))
        second = select_one(router, build_request_id("t2", 0))

        assert first == slot("http://w1:8888", 0)
        assert second == slot("http://w1:8888", 1)
        assert counts_of(router) == {
            slot("http://w1:8888", 0): 1,
            slot("http://w1:8888", 1): 1,
        }

    def test_select_slot_is_sticky_per_session(self):
        """Every turn of one trajectory attempt stays on the same slot."""
        router = make_router()
        self._register(router, "http://w1:8888", dp_size=2)
        request_id = build_request_id("traj-001", 0)

        first = select_one(router, request_id)
        second = select_one(router, request_id)

        assert first == second
        assert counts_of(router)[first] == 2
        assert router.session_id_to_slots[request_id]["regular"] == first

    def test_set_routed_dp_rank_injects_for_multi_dp_worker(self):
        """A multi-DP worker gets routed_dp_rank added to its /generate body."""
        router = make_router()
        self._register(router, "http://w1:8888", dp_size=2)
        body = json.dumps({"input_ids": [1, 2, 3], "rid": "r"}).encode()

        out = router._inject(body, {"regular": slot("http://w1:8888", 1)}, worker_type="regular", room=0)

        assert json.loads(out)["routed_dp_rank"] == 1

    def test_set_routed_dp_rank_noop_for_single_dp_worker(self):
        """A single-DP worker's body is forwarded untouched (no DP attention)."""
        router = make_router()
        self._register(router, "http://w1:8888", dp_size=1)
        body = json.dumps({"input_ids": [1, 2, 3], "rid": "r"}).encode()

        out = router._inject(body, {"regular": slot("http://w1:8888", 0)}, worker_type="regular", room=0)

        assert "routed_dp_rank" not in json.loads(out)

    @pytest.mark.asyncio
    async def test_proxy_injects_routed_dp_rank(self):
        """The proxy hands the selected DP group to SGLang via routed_dp_rank."""
        router = make_router()
        self._register(router, "http://w1:8888", dp_size=2)

        mock_response = MagicMock()
        mock_response.status_code = status.HTTP_200_OK
        mock_response.headers = {"content-type": "application/json"}
        mock_response.aread = AsyncMock(return_value=b'{"text": "ok", "meta_info": {}}')

        async with proxy_client(
            router,
            upstream_body={"input_ids": [1, 2, 3], "rid": build_request_id("req-001", 0)},
            return_value=mock_response,
        ) as (client, request_mock):
            await client.post("/req-001/0/v1/chat/completions", json={"messages": []})

        forwarded = json.loads(request_mock.await_args.kwargs["content"])
        assert forwarded["routed_dp_rank"] == 0
        assert request_mock.await_args.kwargs["url"] == "http://w1:8888/generate"


# ---------------------------------------------------------------------------
# aiohttp upstream client (real transport against a local fake worker)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def fake_worker(mode: str = "ok"):
    """Run a raw HTTP/1.1 worker on 127.0.0.1 and yield ``(url, stats)``.

    mode: ``ok`` answers and keeps the connection alive, ``drop`` closes without answering,
    ``status500`` answers HTTP 500. ``stats`` counts ``connections`` and ``requests``.
    """
    stats: Counter[str] = Counter()
    writers: set[asyncio.StreamWriter] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        stats["connections"] += 1
        writers.add(writer)
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                length = next(
                    (int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                     if line.lower().startswith(b"content-length:")),
                    0,
                )
                body = await reader.readexactly(length) if length else b""
                stats["requests"] += 1
                if mode == "drop":
                    break
                code, reason = (500, "Internal Server Error") if mode == "status500" else (200, "OK")
                payload = json.dumps({"text": "ok", "echo": json.loads(body or b"{}")}).encode()
                writer.write(
                    f"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writers.discard(writer)
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", stats
    finally:
        for writer in list(writers):
            writer.close()
        server.close()
        await server.wait_closed()


def make_aiohttp_router(worker_url: str) -> Router:
    """Router using the pooled aiohttp upstream client, with one routable worker."""
    router = make_router()
    register(router, worker_url)
    return router


AIOHTTP_UPSTREAM_BODY = {"input_ids": [1, 2, 3], "rid": build_request_id("req-001", 0)}

class TestAiohttpUpstream:
    """Forwarding over one pooled aiohttp session instead of a client per request."""

    @pytest.mark.asyncio
    async def test_forwards_and_reuses_pooled_connection(self):
        """Body, status and JSON pass through; sequential forwards share one connection."""
        async with fake_worker("ok") as (url, stats):
            router = make_aiohttp_router(url)
            try:
                async with make_client(router, upstream_body=AIOHTTP_UPSTREAM_BODY) as client:
                    responses = [
                        await client.post("/req-001/0/v1/chat/completions", json={"messages": []})
                        for _ in range(3)
                    ]
            finally:
                await router.shutdown()

        assert [r.status_code for r in responses] == [status.HTTP_200_OK] * 3
        assert responses[0].json() == {"text": "ok", "echo": AIOHTTP_UPSTREAM_BODY}
        assert responses[0].headers["content-type"] == "application/json"
        assert stats == Counter(connections=1, requests=3)
        assert counts_of(router)[slot(url)] == 0

    @pytest.mark.asyncio
    async def test_dropped_connection_returns_502_without_resend(self):
        """The worker may already be generating, so a dropped request is never resent."""
        async with fake_worker("drop") as (url, stats):
            router = make_aiohttp_router(url)
            try:
                async with make_client(router, upstream_body=AIOHTTP_UPSTREAM_BODY) as client:
                    response = await client.post("/req-001/0/v1/chat/completions", json={"messages": []})
            finally:
                await router.shutdown()

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert stats["requests"] == 1
        assert counts_of(router)[slot(url)] == 0

    @pytest.mark.asyncio
    async def test_worker_5xx_forwarded_without_resend(self):
        """An HTTP 5xx is a real worker answer: forwarded unchanged, not retried."""
        async with fake_worker("status500") as (url, stats):
            router = make_aiohttp_router(url)
            try:
                async with make_client(router, upstream_body=AIOHTTP_UPSTREAM_BODY) as client:
                    response = await client.post("/req-001/0/v1/chat/completions", json={"messages": []})
            finally:
                await router.shutdown()

        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        assert response.json()["text"] == "ok"
        assert stats["requests"] == 1

    @pytest.mark.asyncio
    async def test_unreachable_worker_returns_502(self):
        """Connection refused maps to 502 like the httpx path and releases the slot."""
        url = "http://127.0.0.1:1"  # privileged port, nothing listens: connection refused
        router = make_aiohttp_router(url)
        try:
            async with make_client(router, upstream_body=AIOHTTP_UPSTREAM_BODY) as client:
                response = await client.post("/req-001/0/v1/chat/completions", json={"messages": []})
        finally:
            await router.shutdown()

        assert response.status_code == status.HTTP_502_BAD_GATEWAY
        assert "Upstream request failed" in response.json()["error"]
        assert counts_of(router)[slot(url)] == 0

    @pytest.mark.asyncio
    async def test_shutdown_closes_session_owned_by_another_loop(self):
        """In production the session lives on the router thread's loop; shutdown runs elsewhere."""
        router = make_aiohttp_router("http://w1:8888")
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        try:
            async def _create():
                return router._get_generate_session()

            session = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_create(), loop))
            assert not session.closed
            await router.shutdown()
            assert session.closed
            assert router._generate_session is None
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            loop.close()