"""Unit tests for SglangEngine non-leader shutdown and node_rank calculation.

ray and sglang are stubbed so these tests run without a GPU cluster or SGLang installed.
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from omegaconf import OmegaConf

_ORIGINAL_SYS_MODULES: dict[str, object] = {}

engine = None
kill_process_tree_mock = None


def _stub(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _forget_module(name: str) -> None:
    """Drop ``name`` so the next import re-executes it against the stubs."""
    sys.modules.pop(name, None)
    parent_name, _, attribute = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None and hasattr(parent, attribute):
        delattr(parent, attribute)


def setup_module(module):
    """Install ray/sglang stubs and import the engine module."""
    global engine, kill_process_tree_mock
    for name in [
        "ray",
        "requests",
        "sglang",
        "sglang.srt",
        "sglang.srt.server_args",
        "sglang.srt.utils",
        "sglang.srt.utils.auth",
        "coda.backends.sglang.engine",
        "coda.backends.replica_group",
    ]:
        _ORIGINAL_SYS_MODULES[name] = sys.modules.get(name)

    kill_process_tree_mock = MagicMock()
    ray_stub = _stub("ray")
    ray_stub.remote = lambda *args, **kwargs: (lambda cls: cls)
    ray_stub.get = lambda refs: refs
    _stub("requests", post=MagicMock(), get=MagicMock())
    _stub("sglang")
    _stub("sglang.srt")
    _stub("sglang.srt.server_args", ServerArgs=MagicMock())
    _stub("sglang.srt.utils", kill_process_tree=kill_process_tree_mock)
    _stub("sglang.srt.utils.auth", admin_auth_headers=MagicMock(return_value={}))

    _forget_module("coda.backends.sglang.engine")
    import coda.backends.sglang.engine as _engine

    engine = _engine


def teardown_module(module):
    """Restore the real modules so later test files are unaffected."""
    for name, original in _ORIGINAL_SYS_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def _make_config(num_gpus_per_node: int = 8):
    return OmegaConf.create(
        {
            "log_level": "INFO",
            "colocate": False,
            "hf_model_path": "/models/m",
            "multimodal": {"enable": False},
            "rollout": {"num_gpus_per_node": num_gpus_per_node},
            "trainer": {"use_rollout_routing_replay": False, "use_fp32_lm_head": False},
        }
    )


class TestLaunchServerProcess:
    """launch_server_process must return the Process handle on all node ranks."""

    def test_nonleader_returns_process_without_waiting_healthy(self):
        fake_proc = MagicMock(pid=12345)
        server_args = SimpleNamespace(
            node_rank=1,
            api_key=None,
            url=lambda: "http://127.0.0.1:2000",
        )
        with (
            patch.object(engine.multiprocessing, "set_start_method"),
            patch.object(engine.multiprocessing, "Process", return_value=fake_proc) as proc_cls,
            patch.object(engine, "_wait_server_healthy") as wait_healthy,
        ):
            result = engine.launch_server_process(server_args)

        proc_cls.assert_called_once_with(target=engine._run_server, args=(server_args,))
        fake_proc.start.assert_called_once_with()
        wait_healthy.assert_not_called()
        assert result is fake_proc

    def test_leader_waits_healthy_and_returns_process(self):
        fake_proc = MagicMock(pid=54321)
        fake_proc.is_alive.return_value = True
        server_args = SimpleNamespace(
            node_rank=0,
            api_key="secret",
            url=lambda: "http://127.0.0.1:2000",
        )
        with (
            patch.object(engine.multiprocessing, "set_start_method"),
            patch.object(engine.multiprocessing, "Process", return_value=fake_proc),
            patch.object(engine, "_wait_server_healthy") as wait_healthy,
        ):
            result = engine.launch_server_process(server_args)

        fake_proc.start.assert_called_once_with()
        wait_healthy.assert_called_once()
        assert wait_healthy.call_args.kwargs["base_url"] == "http://127.0.0.1:2000"
        assert wait_healthy.call_args.kwargs["api_key"] == "secret"
        assert result is fake_proc


class TestNonleaderShutdown:
    """SglangEngine.shutdown() must kill the server process tree on non-leader nodes."""

    def test_nonleader_shutdown_kills_process_tree(self):
        kill_process_tree_mock.reset_mock()
        fake_proc = MagicMock(pid=99887)
        worker = engine.SglangEngine(
            config=_make_config(num_gpus_per_node=8),
            rank=2,
            worker_type="decode",
            base_gpu_id=0,
            engine_args={},
            num_gpus_per_replica=16,
            rank_offset=1,
        )
        with (
            patch.object(engine, "_export_gid_index"),
            patch.object(engine, "launch_server_process", return_value=fake_proc),
        ):
            worker_url = worker.init(
                dist_init_addr="10.0.0.1:6003",
                port=6000,
                nccl_port=6001,
                host="10.0.0.2",
            )

        assert worker_url is None
        assert worker.node_rank == 1
        assert worker.process is fake_proc

        worker.shutdown()
        kill_process_tree_mock.assert_called_once_with(99887)


class TestComputeServerArgsNodeRank:
    """_compute_server_args must compute node_rank relative to rank_offset."""

    def test_default_rank_offset_preserves_backward_compat(self):
        cfg = _make_config(num_gpus_per_node=8)
        args0 = engine._compute_server_args(
            cfg, rank=0, dist_init_addr="127.0.0.1:1", nccl_port=2,
            host="127.0.0.1", port=3, engine_args={}, num_gpus_per_replica=16,
        )
        args1 = engine._compute_server_args(
            cfg, rank=1, dist_init_addr="127.0.0.1:1", nccl_port=2,
            host="127.0.0.1", port=3, engine_args={}, num_gpus_per_replica=16,
        )
        assert args0["nnodes"] == 2
        assert args0["node_rank"] == 0
        assert args1["node_rank"] == 1

    def test_pd_decode_with_odd_rank_offset(self):
        # 1 prefill engine at rank=0, followed by a 2-node decode replica at rank_offset=1 (ranks 1, 2).
        cfg = _make_config(num_gpus_per_node=8)
        decode_node0 = engine._compute_server_args(
            cfg, rank=1, dist_init_addr="10.0.0.1:6003", nccl_port=6001,
            host="10.0.0.1", port=6000, worker_type="decode",
            engine_args={}, num_gpus_per_replica=16, rank_offset=1,
        )
        decode_node1 = engine._compute_server_args(
            cfg, rank=2, dist_init_addr="10.0.0.1:6003", nccl_port=6001,
            host="10.0.0.2", port=6000, worker_type="decode",
            engine_args={}, num_gpus_per_replica=16, rank_offset=1,
        )
        assert decode_node0["node_rank"] == 0
        assert decode_node1["node_rank"] == 1

    def test_multiple_multinode_replicas_with_rank_offset(self):
        cfg = _make_config(num_gpus_per_node=8)
        ranks = [3, 4, 5, 6]
        node_ranks = [
            engine._compute_server_args(
                cfg, rank=r, dist_init_addr="10.0.0.1:6003", nccl_port=6001,
                host="10.0.0.1", port=6000, worker_type="decode",
                engine_args={}, num_gpus_per_replica=16, rank_offset=3,
            )["node_rank"]
            for r in ranks
        ]
        assert node_ranks == [0, 1, 0, 1]


class TestReplicaGroupRankOffset:
    """ReplicaGroup.start_engines must pass rank_offset to SglangEngine actors."""

    def test_start_engines_passes_rank_offset_to_actor(self):
        _forget_module("coda.backends.replica_group")
        from coda.backends.replica_group import ReplicaGroup

        config = OmegaConf.create(
            {
                "rollout": {
                    "backend": "sglang",
                    "num_gpus_per_node": 8,
                    "env_vars": {},
                },
                "agentflow": {"router": {"ip": "127.0.0.1", "port": 8080}},
            }
        )
        replica_config = OmegaConf.create(
            {
                "num_gpus_per_replica": 16,
                "sglang_args": {},
            }
        )

        actor_cls = MagicMock()
        fake_engines = []
        for _ in range(2):
            eng = MagicMock()
            eng.get_ip_port.remote.side_effect = [("10.0.0.1", 6000), ("10.0.0.1", 6000)]
            eng.init.remote.return_value = "init_ref"
            fake_engines.append(eng)
        actor_cls.remote.side_effect = fake_engines

        scheduler = MagicMock()
        scheduler.schedule.side_effect = [(actor_cls, 0), (actor_cls, 1)]
        scheduler.reorder_bundle_list = [{"gpu_id": 0}, {"gpu_id": 0}]

        group = ReplicaGroup(
            config=config,
            replica_config=replica_config,
            scheduler=scheduler,
            num_engines=2,
            worker_type="decode",
            rank_offset=1,
        )
        new_engines, init_handles = group.start_engines()

        assert len(new_engines) == 2
        assert init_handles == ["init_ref", "init_ref"]
        assert actor_cls.remote.call_count == 2
        assert actor_cls.remote.call_args_list[0].kwargs["rank"] == 1
        assert actor_cls.remote.call_args_list[0].kwargs["rank_offset"] == 1
        assert actor_cls.remote.call_args_list[1].kwargs["rank"] == 2
        assert actor_cls.remote.call_args_list[1].kwargs["rank_offset"] == 1
