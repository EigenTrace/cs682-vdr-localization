import pytest
import torch
from torch import nn

from vdrloc.retrieval.offload import StagedModules, keep_embedding_on_cpu

META = torch.device("meta")  # a second device that exists on every machine


def _two_stages():
    """Two one-layer stages; "moving to the GPU" is a clone, recognizable by its new address."""
    a, b = nn.Linear(3, 2), nn.Linear(2, 2)
    stages = StagedModules({"a": [a], "b": [b]}, torch.device("cpu"), move=torch.clone)
    return a, b, stages


def _address(module):
    return module.weight.data.data_ptr()


def test_only_the_active_stage_is_moved():
    a, b, stages = _two_stages()
    home_a, home_b = _address(a), _address(b)
    stages.use("a")
    assert _address(a) != home_a and _address(b) == home_b
    stages.use("b")
    assert _address(a) == home_a and _address(b) != home_b


def test_release_restores_the_original_cpu_tensors():
    a, _, stages = _two_stages()
    before, home = a.weight.detach().clone(), _address(a)
    for name in ("a", "b", "a"):
        stages.use(name)
    stages.release()
    assert _address(a) == home  # the master tensor itself, not a copy of it
    assert torch.equal(a.weight, before)
    assert stages.active is None


def test_unknown_stage_is_an_error_and_keeps_the_current_one():
    a, _, stages = _two_stages()
    home = _address(a)
    stages.use("a")
    with pytest.raises(KeyError):
        stages.use("c")
    assert stages.active == "a" and _address(a) != home


def test_embedding_stays_on_cpu_and_hands_over_to_the_device():
    table = nn.Embedding(5, 4)
    keep_embedding_on_cpu(table, META)
    out = table(torch.tensor([1, 2]))
    assert table.weight.device.type == "cpu"
    assert out.device.type == "meta" and out.shape == (2, 4)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_low_vram_colqwen_matches_the_unsplit_model():
    """Same weights and precision, so the embeddings must match (checked exactly on an RTX 5070)."""
    from PIL import Image, ImageDraw

    from vdrloc.retrieval.colpali import ColEncoder

    image = Image.new("RGB", (850, 1100), "white")
    ImageDraw.Draw(image).text((100, 100), "binary search tree rotation", fill="black")
    texts = ["How does a tree rotation work?"]

    staged = ColEncoder("colqwen2_5", low_vram=True)
    page, query = staged.encode_images([image])[0], staged.encode_queries(texts)[0]

    staged._stages.release()
    staged.model.to(staged.device)  # the stock path; on 8 GB this spills and is slow
    staged.low_vram = False
    ref_page, ref_query = staged.encode_images([image])[0], staged.encode_queries(texts)[0]

    assert torch.equal(page.grid_index, ref_page.grid_index)
    assert torch.allclose(page.embeddings, ref_page.embeddings, atol=1e-3)
    assert torch.allclose(query, ref_query, atol=1e-3)
