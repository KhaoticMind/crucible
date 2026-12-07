"""Unit tests for hardware schema, portability, and discovery."""
from __future__ import annotations

import json
import unittest

from optimizer.hardware.probes import discover_hardware
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)


def _sample_profile(
    system: str = "Linux",
    gpu: GPUInfo | None = None,
    nvcc: str | None = None,
    hipcc: bool = False,
) -> HardwareProfile:
    compilers = {"g++": "g++ 14"}
    if hipcc:
        compilers["hipcc"] = "hipcc 6.2"
    return HardwareProfile(
        schema_version="1.0",
        collected_at="2026-12-06T00:00:00+00:00",
        hostname="test-host",
        os=OSInfo(system=system, release="6.12", version="test", machine="x86_64"),
        cpu=CPUInfo(
            vendor="AuthenticAMD",
            model="Ryzen 7 5700X",
            architecture="x86_64",
            physical_cores=8,
            logical_cores=16,
            isa=["avx2", "fma"],
        ),
        memory=MemoryInfo(total_gib=32.0),
        gpus=[gpu] if gpu else [],
        interconnect=InterconnectInfo(),
        toolchain=ToolchainInfo(
            python_version="3.13.5",
            compilers=compilers,
            build_tools={"cmake": "3.30", "ninja": "1.12", "ccache": "4.10"},
            nvcc_path=nvcc,
        ),
    )


class TestHardwareSchema(unittest.TestCase):
    def test_recommended_backend_across_platforms(self) -> None:
        nvidia_gpu = GPUInfo(index=0, vendor="nvidia", name="RTX 5060 Ti", backend="cuda", compute_capability="12.0")
        self.assertEqual(_sample_profile(gpu=nvidia_gpu, nvcc="/usr/local/cuda/bin/nvcc").recommended_backend(), "cuda")
        self.assertEqual(_sample_profile(gpu=nvidia_gpu, nvcc=None).recommended_backend(), "cpu")

        apple_gpu = GPUInfo(index=0, vendor="apple", name="Apple M4", backend="metal")
        self.assertEqual(_sample_profile(system="Darwin", gpu=apple_gpu).recommended_backend(), "metal")

        amd_gpu = GPUInfo(index=0, vendor="amd", name="RX 7900 XTX", backend="rocm", compute_capability="gfx1100")
        self.assertEqual(_sample_profile(gpu=amd_gpu, hipcc=True).recommended_backend(), "rocm")

        vk_gpu = GPUInfo(index=0, vendor="intel", name="Arc A770", backend="vulkan")
        self.assertEqual(_sample_profile(gpu=vk_gpu).recommended_backend(), "vulkan")

        self.assertEqual(_sample_profile(gpu=None).recommended_backend(), "cpu")

    def test_roundtrip_json_and_fingerprint(self) -> None:
        gpu = GPUInfo(index=0, vendor="nvidia", name="RTX 3050", backend="cuda", vram_gib=6.0, compute_capability="8.6")
        p1 = _sample_profile(gpu=gpu, nvcc="/usr/local/cuda/bin/nvcc")
        raw = p1.to_json()
        p2 = HardwareProfile.from_dict(json.loads(raw))
        self.assertEqual(p1.fingerprint(), p2.fingerprint())
        self.assertEqual(p2.cpu.model, "Ryzen 7 5700X")
        self.assertEqual(p2.gpus[0].compute_capability, "8.6")

    def test_live_static_discovery(self) -> None:
        profile = discover_hardware(measure=False)
        self.assertTrue(profile.cpu.logical_cores >= 1)
        self.assertEqual(len(profile.fingerprint()), 16)
        self.assertIn(profile.recommended_backend(), {"cuda", "metal", "rocm", "vulkan", "cpu"})


if __name__ == "__main__":
    unittest.main()
