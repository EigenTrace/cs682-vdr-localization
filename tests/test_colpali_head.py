import pytest
from torch import nn

from vdrloc.retrieval.colpali import drop_unused_output_head


class _Wrapper(nn.Module):
    """Same shape as ColPali: ``model.model.lm_head`` next to the weights that are used."""

    def __init__(self, body: nn.Module):
        super().__init__()
        self.model = nn.Module()
        self.model.body = body
        self.model.lm_head = nn.Linear(4, 8, bias=False, device="meta")


def test_unloaded_output_head_is_replaced_and_nothing_else_changes():
    body = nn.Linear(4, 4)
    model = _Wrapper(body)
    drop_unused_output_head(model)
    assert isinstance(model.model.lm_head, nn.Identity)
    assert model.model.body is body


def test_any_other_unloaded_weight_is_an_error():
    model = _Wrapper(nn.Linear(4, 4, device="meta"))
    with pytest.raises(RuntimeError, match="not loaded"):
        drop_unused_output_head(model)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_real_colpali_encodes_a_page_and_a_query():
    """A stand-in model cannot catch problems in the real forward pass (it once did not)."""
    import torch
    from PIL import Image

    from vdrloc.retrieval.colpali import ColEncoder

    encoder = ColEncoder("colpali")
    page = encoder.encode_images([Image.new("RGB", (850, 1100), "white")])[0]
    query = encoder.encode_queries(["How does a tree rotation work?"])[0]
    assert page.grid_shape == (32, 32)
    assert torch.isfinite(page.embeddings).all() and torch.isfinite(query).all()
