"""Exercise the evaluator without importing the optional model backends."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def evaluator():
    path = Path(__file__).resolve().parents[1] / "stark_qa" / "evaluator.py"
    spec = importlib.util.spec_from_file_location("evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Evaluator


def test_sparse_candidate_scores(evaluator):
    ids = [7, 4321, 50003]
    ev = evaluator(ids)
    scores = torch.tensor([[3., 2., 1.], [1., 2., 3.]]).t()
    answers = [torch.tensor([7]), torch.tensor([4321, 7])]
    metrics = ["mrr", "hit@1", "recall@2"]
    expected = [
        {"mrr": 1., "hit@1": 1., "recall@2": 1.},
        {"mrr": .5, "hit@1": 0., "recall@2": .5},
    ]
    assert ev.evaluate_batch(torch.tensor(ids), scores, answers, metrics) == expected
    for i in range(2):
        assert ev(dict(zip(ids, scores[:, i])), answers[i], metrics) == expected[i]


def test_partial_predictions_and_non_candidates(evaluator):
    ev = evaluator([100, 3, 50])
    # 7 is outside the candidate set. The missing candidate must rank last.
    predictions = {7: 10., 3: 1., 100: 2.}
    answers = torch.tensor([7, 3])
    metrics = ["mrr", "hit@1", "recall@2"]
    expected = {"mrr": .5, "hit@1": 0., "recall@2": 1.}
    assert ev(predictions, answers, metrics) == expected
    pred = torch.tensor(list(predictions.values()), requires_grad=True).view(-1, 1)
    assert ev.evaluate_batch(list(predictions), pred, [answers], metrics) == [expected]


def test_aligned_scores_reuse_storage(evaluator):
    ids = torch.tensor([2, 4000, 100000])
    ev = evaluator(ids.tolist())
    pred = torch.tensor([[3., 2., 1.]])
    scores, labels = ev._prepare(ids, pred.t(), [torch.tensor([2, 100000])])
    assert scores.data_ptr() == pred.data_ptr()
    assert labels.tolist() == [[True, False, True]]


def test_preserve_order_and_repeated_candidates(evaluator):
    ev = evaluator([5, 2, 5, 3])
    scores, labels = ev._prepare(torch.tensor([2, 5]), torch.tensor([[4.], [3.]]),
                                 [torch.tensor([5])])
    assert scores.tolist() == [[3., 4., 3., 2.]]
    assert labels.tolist() == [[True, False, True, False]]
