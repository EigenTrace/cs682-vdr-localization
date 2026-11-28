import pytest
import torch

from vdrloc import utils


def _fake_hardware(monkeypatch, cuda: bool, xpu: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(utils, "_has_xpu", lambda: xpu)


def test_auto_device_prefers_cuda_then_xpu(monkeypatch):
    _fake_hardware(monkeypatch, cuda=True, xpu=True)
    assert utils.resolve_device("auto").type == "cuda"
    _fake_hardware(monkeypatch, cuda=False, xpu=True)
    assert utils.resolve_device("auto").type == "xpu"


def test_auto_dtype_per_device():
    assert utils.resolve_dtype("auto", torch.device("xpu")) == torch.float16
    assert utils.resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert utils.resolve_dtype("bfloat16", torch.device("xpu")) == torch.bfloat16


def test_cpu_has_a_name_and_no_peak_memory():
    cpu = torch.device("cpu")
    assert utils.device_name(cpu).startswith("cpu")
    assert utils.peak_memory_gb(cpu) is None


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((7, 5), torch.float16), ((8, 9), torch.bfloat16)],  # T4, L4
)
def test_auto_dtype_uses_bf16_only_with_native_support(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)  # counts emulation
    assert utils.resolve_dtype("auto", torch.device("cuda")) == expected
