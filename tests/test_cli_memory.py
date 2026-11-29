import gc
import weakref

from vdrloc import cli, pipeline


class _Retriever:
    """Stands in for a retriever, which holds a whole model."""


def test_retrieve_frees_each_retriever_before_the_next_corpus(monkeypatch):
    """Keeping the previous one would put two models on the GPU while the next corpus loads."""
    made: list[weakref.ref] = []
    alive_at_start: list[int] = []

    def fake_run_retrieval(corpus, cfg, k=100):
        gc.collect()
        alive_at_start.append(sum(ref() is not None for ref in made))
        retriever = _Retriever()
        made.append(weakref.ref(retriever))
        return {"corpus": corpus}, retriever

    monkeypatch.setattr(pipeline, "run_retrieval", fake_run_retrieval)
    monkeypatch.setattr(cli, "_load", lambda name, **kwargs: name)
    monkeypatch.setattr(cli, "_cfg", lambda args: {"type": "fake"})

    cli.main(["retrieve", "--corpora", "hr", "pharmaceuticals", "finance_en", "--retriever", "x"])

    assert alive_at_start == [0, 0, 0]
