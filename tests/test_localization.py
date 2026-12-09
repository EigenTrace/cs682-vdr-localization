import math

import numpy as np
import pytest
import torch

from vdrloc.data.schema import EvidenceBox, Qrel
from vdrloc.localization.attribution import patch_attribution
from vdrloc.localization.baselines import center_prior, word_match_heatmap
from vdrloc.localization.geometry import (
    boxes_to_pixel_mask,
    cell_box,
    cells_to_box,
    cells_to_pixel_mask,
    peak_cell,
    peak_window,
    top_fraction_cells,
)
from vdrloc.localization.metrics import (
    dice,
    iou,
    localize_pair,
    pointing_hit,
    summarize,
    zone_scores,
)
from vdrloc.retrieval.late_interaction import PageEmbedding
from vdrloc.viz.rq1 import write_report


# ---- attribution --------------------------------------------------------------------------------
def _page_with_target_cell(target=(1, 2), ny=3, nx=4, dim=8):
    """Page whose patch at `target` equals the single query vector; 2 prompt tokens first."""
    g = torch.Generator().manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(1, dim, generator=g), dim=1)
    prompt = torch.nn.functional.normalize(torch.randn(2, dim, generator=g), dim=1) * 0.1
    cells = torch.nn.functional.normalize(torch.randn(ny * nx, dim, generator=g), dim=1) * 0.1
    cells[target[0] * nx + target[1]] = q[0]
    emb = torch.cat([prompt, cells])
    grid = torch.arange(2, 2 + ny * nx).view(ny, nx)
    return q, PageEmbedding(emb, grid, (400, 300))


@pytest.mark.parametrize("method", ["argmax", "max", "mean", "argmax_smooth"])
def test_heatmap_peaks_on_the_matching_patch(method):
    q, page = _page_with_target_cell()
    attr = patch_attribution(q, page, method)
    assert attr.heatmap.shape == (3, 4)
    assert peak_cell(attr.heatmap) == (1, 2)
    assert attr.score == pytest.approx(1.0, abs=1e-5)


def test_argmax_credit_decomposes_the_score():
    q, page = _page_with_target_cell()
    q2 = torch.cat([q, page.embeddings[:1] * 10])  # second query token wins a prompt token
    attr = patch_attribution(q2, page, "argmax")
    assert 0 < attr.spatial_share < 1
    assert float(attr.heatmap.sum()) == pytest.approx(attr.spatial_share * attr.score, abs=1e-2)


def test_unknown_method_raises():
    q, page = _page_with_target_cell()
    with pytest.raises(ValueError):
        patch_attribution(q, page, "gradcam")


# ---- geometry -----------------------------------------------------------------------------------
def test_cell_geometry():
    assert cell_box(1, 2, ny=4, nx=5, width=500, height=400) == (200.0, 100.0, 300.0, 200.0)
    mask = torch.zeros(4, 5, dtype=torch.bool)
    mask[1, 2] = mask[2, 3] = True
    assert cells_to_box(mask, 500, 400) == (200.0, 100.0, 400.0, 300.0)


def test_top_fraction_cells_counts():
    heat = torch.arange(20.0).view(4, 5)
    m = top_fraction_cells(heat, 0.1)
    assert int(m.sum()) == 2 and bool(m[3, 4]) and bool(m[3, 3])
    assert int(top_fraction_cells(heat, 0.001).sum()) == 1


def test_cell_and_box_masks_line_up():
    cells = torch.zeros(4, 5, dtype=torch.bool)
    cells[1, 2] = True
    a = cells_to_pixel_mask(cells, 500, 400, scale=0.1)
    b = boxes_to_pixel_mask([(200, 100, 300, 200)], 500, 400, scale=0.1)
    assert a.shape == b.shape == (40, 50)
    assert np.array_equal(a, b)


def test_peak_window_stays_inside_and_has_requested_area():
    heat = torch.zeros(10, 10)
    heat[0, 9] = 1.0  # top-right corner
    x1, y1, x2, y2 = peak_window(heat, 1000, 2000, area_fraction=0.09)
    assert 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 2000
    assert (x2 - x1) * (y2 - y1) == pytest.approx(0.09 * 1000 * 2000)
    assert x2 == pytest.approx(1000) and y1 == pytest.approx(0)


# ---- metrics ------------------------------------------------------------------------------------
def test_dice_and_iou():
    a = np.array([[1, 1, 0, 0]], dtype=bool)
    b = np.array([[0, 1, 1, 0]], dtype=bool)
    assert dice(a, b) == pytest.approx(0.5)
    assert iou(a, b) == pytest.approx(1 / 3)
    empty = np.zeros_like(a)
    assert dice(empty, empty) == 1.0


def test_perfect_heatmap_scores_high_and_points_correctly():
    w, h, ny, nx = 400, 400, 10, 10
    box = EvidenceBox(0, 120, 200, 200, 280)  # exactly cells rows 5-6, cols 3-4
    heat = torch.zeros(ny, nx)
    heat[5:7, 3:5] = 1.0
    qrel = Qrel(1, 1, 2, ("Text",), (box,))
    assert pointing_hit(heat, qrel.boxes, w, h)
    z = zone_scores(heat, qrel, w, h, "oracle", scale=0.5)
    assert z["dice"] == pytest.approx(1.0) and z["annotator"] == 0
    out = localize_pair(heat, qrel, w, h, fractions=(0.04, "oracle"), scale=0.5)
    assert out["dice@0.04"] == pytest.approx(1.0) and out["pointing"] is True


def test_best_annotator_counts():
    w = h = 100
    heat = torch.zeros(10, 10)
    heat[0, 0] = 1.0
    qrel = Qrel(1, 1, 2, (), (EvidenceBox(0, 50, 50, 100, 100), EvidenceBox(1, 0, 0, 10, 10)))
    z = zone_scores(heat, qrel, w, h, "oracle", scale=1.0)
    assert z["annotator"] == 1 and z["dice"] == pytest.approx(1.0)


def test_summarize_skips_nan_and_rates_booleans():
    rows = [{"pointing": True, "dice@0.1": 0.5}, {"pointing": False, "dice@0.1": math.nan}]
    s = summarize(rows)
    assert s["pointing"] == 0.5 and s["dice@0.1"] == 0.5 and s["n"] == 2


# ---- baselines ----------------------------------------------------------------------------------
def test_center_prior_peaks_in_the_middle():
    assert peak_cell(center_prior(9, 9)) == (4, 4)


def test_word_match_lights_up_the_matching_word():
    words = [("Python", (0, 0, 100, 50)), ("variable", (300, 300, 400, 350))]
    heat = word_match_heatmap(
        "variable names in Python?",
        words,
        ny=8,
        nx=8,
        width=400,
        height=400,
        idf={"variable": 3.0, "python": 1.0},
    )
    assert peak_cell(heat) == (6, 6)
    assert float(heat[0, 0]) > 0


def test_rq1_report_uses_saved_outputs(tmp_path):
    import csv
    import json

    folder = tmp_path / "results" / "computer_science" / "colsmol"
    folder.mkdir(parents=True)
    summary = {
        "argmax": {
            "all": {"n": 2},
            "by_content_type": {
                "Text": {"n": 2, "dice@oracle": 0.4, "pointing": 0.5, "spatial_share": 0.7}
            },
        }
    }
    (folder / "localization_summary.json").write_text(json.dumps(summary))
    misses = [
        {
            "query_id": 2,
            "corpus_id": 8,
            "content_types": ["Text"],
            "pointing": False,
            "dice@oracle": 0.2,
            "spatial_share": 0.7,
        },
        {
            "query_id": 1,
            "corpus_id": 7,
            "content_types": ["Text"],
            "pointing": True,
            "dice@oracle": 0.1,
        },
    ]
    (folder / "localization_argmax.jsonl").write_text("\n".join(json.dumps(row) for row in misses))
    table, figure, review = write_report(["dev"], ["colsmol"], tmp_path / "out", tmp_path)
    with table.open() as handle:
        assert list(csv.DictReader(handle))[0]["dice@oracle"] == "0.4"
    with review.open() as handle:
        assert [row["query_id"] for row in csv.DictReader(handle)] == ["2"]
    assert figure.stat().st_size > 0


def test_word_and_pad_maps_split_the_argmax_credit():
    q, page = _page_with_target_cell()
    g = torch.Generator().manual_seed(1)
    extra = torch.nn.functional.normalize(torch.randn(11, q.shape[1], generator=g), dim=1)
    query = torch.cat([q, extra])  # 2 "word" tokens + 10 "pad" tokens
    full = patch_attribution(query, page, "argmax")
    words = patch_attribution(query, page, "argmax_words")
    pads = patch_attribution(query, page, "argmax_pads")
    assert words.score + pads.score == pytest.approx(full.score, abs=1e-5)
    # the tie-break term is added to each map once, so compare the credited cells only
    assert torch.allclose(words.heatmap + pads.heatmap, full.heatmap, atol=1e-3)
    with pytest.raises(ValueError):
        patch_attribution(q, page, "argmax_pads")  # a 1-token query has no 10 pads
