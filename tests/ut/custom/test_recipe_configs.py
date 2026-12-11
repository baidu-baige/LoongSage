from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig

from coda.agentflow.tokenizer_manager import _load_chat_template
from coda.utils.path_utils import CONF_DIR

REPO_ROOT = CONF_DIR.parent


@pytest.mark.parametrize(
    ("extension", "config_name", "agent_name"),
    [
        ("coda/custom/countdown/conf", "countdown_1gpu", "countdown"),
        ("coda/custom/rlcd2/conf", "rlcd2_4b_h20_1node", "rlcd2"),
        ("conf", "qwen3_30b_a3b/dapo_h20_1node", None),
    ],
)
def test_recipe_composes_with_framework_defaults(monkeypatch, extension, config_name, agent_name):
    monkeypatch.chdir(REPO_ROOT)
    config_dir = REPO_ROOT / extension
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name=config_name, return_hydra_config=True)

    assert config.agentflow.agent_workers == 8
    assert config.data_source.agent.name == agent_name
    if agent_name == "rlcd2":
        hydra_config = HydraConfig.instance()
        monkeypatch.setattr(hydra_config, "cfg", None)
        hydra_config.set_config(config)

        template_path = config.agentflow.tokenizer.custom_chat_template_path
        assert Path(template_path).name == template_path
        assert _load_chat_template(template_path) == (config_dir / template_path).read_text(encoding="utf-8")
