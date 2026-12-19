"""Ascend runtime settings shared by Megatron and SGLang."""
import logging
import os
import re
import subprocess
from itertools import groupby

logger = logging.getLogger(__name__)


def configure_hccl_ports():
    """Let colocated workers pick free ports unless the deployment specifies ranges."""
    os.environ.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")


def configure_cpu_affinity():
    if "CPU_AFFINITY_CONF" in os.environ:
        return
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if not visible:
        os.environ["CPU_AFFINITY_CONF"] = "1,npu_affine:1"
        return
    try:
        topology = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True, timeout=10)
        ranges = _binding_ranges(visible.split(","), topology, os.sched_getaffinity(0))
        os.environ["CPU_AFFINITY_CONF"] = f"1,{ranges}"
    except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        logger.warning("Skipping automatic NPU CPU binding for devices %s: %s", visible, exc)


def _binding_ranges(visible, topology, allowed):
    # Ray remaps each assigned NPU to logical device 0. Divide each NUMA
    # node's cores among all of its physical NPUs before applying that mask.
    affinity = dict(re.findall(r"^NPU(\d+)\s+.*?\s+([\d,-]+)\s*$", topology, re.MULTILINE))
    ranges = []
    for logical, physical in enumerate(visible):
        mask = affinity[physical]
        peers = sorted((n for n, m in affinity.items() if m == mask), key=int)
        cpus = []
        for part in mask.split(","):
            start, _, end = part.partition("-")
            cpus.extend(range(int(start), int(end or start) + 1))
        cpus = sorted(allowed.intersection(cpus))
        i, n = peers.index(physical), len(peers)
        cores = cpus[i * len(cpus) // n : (i + 1) * len(cpus) // n]
        if not cores:
            raise ValueError(f"No available CPU cores for NPU {physical}")
        for _, group in groupby(enumerate(cores), key=lambda pair: pair[1] - pair[0]):
            block = list(group)
            ranges.append(f"npu{logical}:{block[0][1]}-{block[-1][1]}")
    return ",".join(ranges)
