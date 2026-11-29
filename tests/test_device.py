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
    ("supported", "expected"), [(True, torch.bfloat16), (False, torch.float16)]
)
def test_auto_dtype_on_cuda_follows_bf16_support(monkeypatch, supported, expected):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: supported)
    assert utils.resolve_dtype("auto", torch.device("cuda")) == expected
