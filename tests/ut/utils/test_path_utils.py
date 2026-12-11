from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig

from coda.utils import path_utils


def test_resolve_conf_path_without_hydra(monkeypatch, tmp_path):
    conf = tmp_path / "conf"
    conf.mkdir()
    (tmp_path / "root.txt").touch()
    (conf / "existing.txt").touch()
    monkeypatch.setattr(path_utils, "CONF_DIR", conf)
    monkeypatch.setattr(HydraConfig.instance(), "cfg", None)

    assert path_utils.resolve_conf_path(None) is None
    assert path_utils.resolve_conf_path("") is None
    assert path_utils.resolve_conf_path(tmp_path / "absolute.txt") == str(tmp_path / "absolute.txt")
    assert path_utils.resolve_conf_path("existing.txt") == str(conf / "existing.txt")
    assert path_utils.resolve_conf_path("missing.txt") == str(conf / "missing.txt")
    assert path_utils.resolve_conf_path("root.txt") == str(tmp_path / "root.txt")


def test_resolve_conf_path_prefers_conf_then_actual_recipe_directory(monkeypatch, tmp_path):
    conf = tmp_path / "conf"
    primary = tmp_path / "recipes" / "group"
    conf.mkdir()
    primary.mkdir(parents=True)
    (primary / "demo.yaml").write_text("{}\n", encoding="utf-8")
    for directory in (conf, primary, tmp_path):
        (directory / "shared.txt").touch()
    (primary / "local.txt").touch()
    (tmp_path / "local.txt").touch()

    monkeypatch.setattr(path_utils, "CONF_DIR", conf)
    with initialize_config_dir(config_dir=str(primary.parent), version_base=None):
        config = compose(config_name="group/demo", return_hydra_config=True)
    hydra_config = HydraConfig.instance()
    monkeypatch.setattr(hydra_config, "cfg", None)
    hydra_config.set_config(config)

    assert path_utils.resolve_conf_path("shared.txt") == str(conf / "shared.txt")
    assert path_utils.resolve_conf_path("local.txt") == str(primary / "local.txt")
