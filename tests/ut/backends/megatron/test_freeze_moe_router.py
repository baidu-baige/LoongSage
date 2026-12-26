"""CPU unit tests for trainer.freeze_moe_router and _freeze_moe_router."""
import importlib
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf


def _import_megatron_train_worker():
    """Import ``coda.backends.megatron.megatron_train_worker`` on CPU.

    When Megatron-Core or Ray are not installed (CPU-only CI / local env),
    stub only the missing third-party / GPU-only modules in ``sys.modules`` so
    the real ``megatron_train_worker.py`` can be imported and tested directly.
    """
    try:
        import coda.backends.megatron.megatron_train_worker as mtw
        return mtw
    except ImportError:
        pass

    stubs: dict[str, types.ModuleType] = {}

    def _ensure_stub(name: str, is_pkg: bool = False) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        if name in stubs:
            return stubs[name]
        mod = types.ModuleType(name)
        if is_pkg:
            mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    # Stub optional runtime dependencies if missing
    for pkg in ("ray", "pynvml", "mlflow", "pandas", "wandb"):
        if pkg not in sys.modules:
            try:
                importlib.import_module(pkg)
            except ImportError:
                _ensure_stub(pkg, is_pkg=True)

    # Stub megatron.* hierarchy
    megatron_pkgs = [
        "megatron",
        "megatron.core",
        "megatron.core.tensor_parallel",
        "megatron.core.distributed",
        "megatron.core.optimizer",
        "megatron.core.optimizer.cpu_offloading",
        "megatron.core.optimizer.cpu_offloading.hybrid_optimizer",
        "megatron.core.optimizer_param_scheduler",
        "megatron.core.utils",
        "megatron.bridge",
    ]
    for pkg in megatron_pkgs:
        _ensure_stub(pkg, is_pkg=True)

    stubs["megatron.core"].parallel_state = MagicMock()
    stubs["megatron.core.tensor_parallel"].model_parallel_cuda_manual_seed = MagicMock()
    stubs["megatron.core.distributed"].DistributedDataParallelConfig = MagicMock()
    stubs["megatron.core.distributed"].finalize_model_grads = MagicMock()
    stubs["megatron.core.distributed"].DistributedDataParallel = MagicMock()
    stubs["megatron.core.optimizer"].get_megatron_optimizer = MagicMock()
    stubs["megatron.core.optimizer"].OptimizerConfig = MagicMock()
    stubs["megatron.core.optimizer.cpu_offloading.hybrid_optimizer"].HybridDeviceOptimizer = MagicMock()
    stubs["megatron.core.optimizer_param_scheduler"].OptimizerParamScheduler = MagicMock()
    stubs["megatron.core.utils"].get_model_config = MagicMock()
    stubs["megatron.bridge"].AutoBridge = MagicMock()

    # Stub coda.backends.megatron package & GPU-only sibling submodules so
    # importing megatron_train_worker does not trigger actor/critic imports.
    pkg_dir = str(Path(__file__).resolve().parents[4] / "coda" / "backends" / "megatron")
    coda_megatron = types.ModuleType("coda.backends.megatron")
    coda_megatron.__path__ = [pkg_dir]  # type: ignore[attr-defined]
    stubs["coda.backends.megatron"] = coda_megatron
    stubs["coda.backends.megatron.monkey_patch"] = types.ModuleType("coda.backends.megatron.monkey_patch")

    ckpt_mod = types.ModuleType("coda.backends.megatron.checkpoint")
    ckpt_mod.async_calls = MagicMock()
    ckpt_mod.load_checkpoint = MagicMock()
    ckpt_mod.load_model_weights = MagicMock()
    ckpt_mod.save_checkpoint = MagicMock()
    stubs["coda.backends.megatron.checkpoint"] = ckpt_mod

    mp_mod = types.ModuleType("coda.backends.megatron.mixed_precision")
    mp_mod.KeepFP32Module = MagicMock()
    stubs["coda.backends.megatron.mixed_precision"] = mp_mod

    with patch.dict(sys.modules, stubs):
        return importlib.import_module("coda.backends.megatron.megatron_train_worker")


mtw = _import_megatron_train_worker()
_freeze_moe_router = mtw._freeze_moe_router
MegatronTrainWorker = mtw.MegatronTrainWorker


class _TinyRouter(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, with_expert_bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim))
        self.bias = nn.Parameter(torch.randn(num_experts))
        if with_expert_bias:
            self.frozen_expert_bias = False


class _TinyMLP(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, with_expert_bias: bool = True):
        super().__init__()
        self.router = _TinyRouter(hidden_dim, num_experts, with_expert_bias=with_expert_bias)
        self.experts = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = x @ self.router.weight.t() + self.router.bias
        gates = torch.softmax(logits, dim=-1).mean(dim=-1, keepdim=True)
        return self.experts(x) * gates


class _TinyMoEModel(nn.Module):
    def __init__(self, hidden_dim: int = 8, num_experts: int = 4, with_expert_bias: bool = True):
        super().__init__()
        self.self_attention = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mlp = _TinyMLP(hidden_dim, num_experts, with_expert_bias=with_expert_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.self_attention(x))


class _TinyTopLevelRouterModel(nn.Module):
    """Model where ``router`` sits directly on the module (name == 'router')."""

    def __init__(self, hidden_dim: int = 8, num_experts: int = 4):
        super().__init__()
        self.self_attention = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.router = _TinyRouter(hidden_dim, num_experts, with_expert_bias=True)
        self.experts = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attention(x)
        logits = h @ self.router.weight.t() + self.router.bias
        gates = torch.softmax(logits, dim=-1).mean(dim=-1, keepdim=True)
        return self.experts(h) * gates


class TestFreezeMoeRouterHook:
    def test_freeze_router_params_and_optimizer_step(self):
        torch.manual_seed(0)
        model = _TinyMoEModel(hidden_dim=8, num_experts=4, with_expert_bias=True)
        init_router_w = model.mlp.router.weight.detach().clone()
        init_router_b = model.mlp.router.bias.detach().clone()
        init_experts_w = model.mlp.experts.weight.detach().clone()
        init_attn_w = model.self_attention.weight.detach().clone()

        returned = _freeze_moe_router([model])
        assert returned == [model]

        assert model.mlp.router.weight.requires_grad is False
        assert model.mlp.router.bias.requires_grad is False
        assert model.mlp.router.frozen_expert_bias is True
        assert model.mlp.experts.weight.requires_grad is True
        assert model.self_attention.weight.requires_grad is True

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-2,
        )
        x = torch.randn(4, 8)
        loss = model(x).pow(2).sum()
        loss.backward()
        opt.step()

        assert model.mlp.router.weight.grad is None
        assert model.mlp.router.bias.grad is None
        assert torch.equal(model.mlp.router.weight, init_router_w)
        assert torch.equal(model.mlp.router.bias, init_router_b)

        assert model.mlp.experts.weight.grad is not None
        assert model.self_attention.weight.grad is not None
        assert not torch.equal(model.mlp.experts.weight, init_experts_w)
        assert not torch.equal(model.self_attention.weight, init_attn_w)

    def test_freeze_direct_router_module_and_nested_layers(self):
        direct_model = _TinyTopLevelRouterModel()
        _freeze_moe_router([direct_model])
        assert direct_model.router.weight.requires_grad is False
        assert direct_model.router.bias.requires_grad is False
        assert direct_model.router.frozen_expert_bias is True
        assert direct_model.experts.weight.requires_grad is True
        assert direct_model.self_attention.weight.requires_grad is True

        nested_model = nn.Module()
        nested_model.layers = nn.ModuleList([_TinyMoEModel(with_expert_bias=False)])
        _freeze_moe_router([nested_model])
        router = nested_model.layers[0].mlp.router
        assert router.weight.requires_grad is False
        assert router.bias.requires_grad is False
        assert not hasattr(router, "frozen_expert_bias")
        assert nested_model.layers[0].mlp.experts.weight.requires_grad is True


class _DummyTrainWorker(MegatronTrainWorker):
    """Concrete subclass of MegatronTrainWorker for testing ``init``."""

    def train(self, step, rollout_data_ref):
        pass


def _make_init_config(freeze_moe_router: bool):
    return OmegaConf.create(
        {
            "seed": 42,
            "hf_model_path": "/tmp/fake_hf",
            "checkpoint_path": "/tmp/fake_ckpt",
            "trainer": {
                "forward_only": True,
                "deterministic_mode": False,
                "freeze_moe_router": freeze_moe_router,
            },
            "megatron": {
                "model": {
                    "tensor_model_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                    "virtual_pipeline_model_parallel_size": None,
                    "context_parallel_size": 1,
                    "expert_model_parallel_size": 1,
                    "expert_tensor_parallel_size": None,
                },
                "ddp_config": {},
                "keep_fp32_weights": {},
            },
        }
    )


class TestMegatronTrainWorkerInitFreezeRouter:
    @pytest.mark.parametrize("freeze", [True, False])
    def test_init_registers_freeze_hook_and_bias_rate(self, freeze):
        worker = _DummyTrainWorker.__new__(_DummyTrainWorker)
        worker.world_size = 1
        worker.rank = 0

        transformer_cfg = MagicMock()
        transformer_cfg.moe_router_bias_update_rate = 0.001

        model_config = MagicMock()
        model_config.transformer = transformer_cfg
        model_config.moe_router_bias_update_rate = 0.001
        model_config.pre_wrap_hooks = []

        mock_bridge = MagicMock()
        mock_bridge.get_model_config.return_value = model_config
        mock_bridge.get_model.return_value = []

        config = _make_init_config(freeze_moe_router=freeze)

        with (
            patch.object(mtw.TrainWorker, "init", return_value=None),
            patch.object(mtw, "configure_tracking"),
            patch.object(mtw, "parallel_state"),
            patch.object(mtw, "model_parallel_cuda_manual_seed"),
            patch.object(mtw, "find_latest_ckpt_path", return_value=None),
            patch.object(mtw, "DistributedDataParallelConfig", return_value=MagicMock()),
            patch.object(mtw, "convert_overrides", return_value={}),
            patch.object(mtw, "get_type_hints", return_value={}),
            patch.object(mtw.AutoBridge, "from_hf_pretrained", return_value=mock_bridge),
        ):
            worker.init(config, "127.0.0.1", 29500)

        mock_bridge.get_model.assert_called_once()
        if freeze:
            assert _freeze_moe_router in model_config.pre_wrap_hooks
            assert model_config.moe_router_bias_update_rate == 0.0
            assert transformer_cfg.moe_router_bias_update_rate == 0.0
        else:
            assert _freeze_moe_router not in model_config.pre_wrap_hooks
            assert model_config.moe_router_bias_update_rate == 0.001
            assert transformer_cfg.moe_router_bias_update_rate == 0.001
