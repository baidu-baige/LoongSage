import os
import subprocess
from unittest.mock import patch

import pytest

from coda.platforms.ascend.runtime import configure_cpu_affinity, configure_hccl_ports


@pytest.fixture(autouse=True)
def clean_runtime_env():
    with patch.dict(os.environ):
        os.environ.pop("CPU_AFFINITY_CONF", None)
        os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
        os.environ.pop("HCCL_HOST_SOCKET_PORT_RANGE", None)
        os.environ.pop("HCCL_NPU_SOCKET_PORT_RANGE", None)
        yield


def test_hccl_ports_default_to_auto():
    configure_hccl_ports()
    assert os.environ["HCCL_HOST_SOCKET_PORT_RANGE"] == "auto"
    assert os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] == "auto"


def test_hccl_ports_preserve_explicit_range():
    os.environ["HCCL_HOST_SOCKET_PORT_RANGE"] = "60000-60099"
    configure_hccl_ports()
    assert os.environ["HCCL_HOST_SOCKET_PORT_RANGE"] == "60000-60099"
    assert os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] == "auto"


def test_remapped_devices_share_only_local_allowed_cores():
    topology = """NPU0  X    SYS  HCCS  0-3,8-11
NPU1  SYS  X    SYS   4-7,12-15
NPU2  HCCS SYS  X     0-3,8-11
"""
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "2,0"
    with patch.object(subprocess, "check_output", return_value=topology), patch.object(
        os, "sched_getaffinity", return_value={0, 1, 2, 8, 9, 11, 12}
    ):
        configure_cpu_affinity()
    assert os.environ["CPU_AFFINITY_CONF"] == "1,npu0:8-9,npu0:11-11,npu1:0-2"


def test_unmasked_devices_use_native_affinity():
    configure_cpu_affinity()
    assert os.environ["CPU_AFFINITY_CONF"] == "1,npu_affine:1"


def test_respect_explicit_disable():
    os.environ["CPU_AFFINITY_CONF"] = "0"
    configure_cpu_affinity()
    assert os.environ["CPU_AFFINITY_CONF"] == "0"


def test_missing_topology_skips_binding():
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "2"
    with patch.object(subprocess, "check_output", side_effect=FileNotFoundError):
        configure_cpu_affinity()
    assert "CPU_AFFINITY_CONF" not in os.environ
