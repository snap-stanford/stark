"""Exercise scalar and batched evaluation without model downloads."""

import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch


class Queries:
    def get_idx_split(self, test_ratio):
        return {"test": torch.tensor([2, 0, 1][:int(3 * test_ratio)])}

    def __getitem__(self, idx):
        return "query", idx, [idx], None


class Scores:
    def __init__(self):
        self.calls = []
        self.stop = False

    def forward(self, query, ids):
        if self.stop and self.calls:
            raise InterruptedError
        if isinstance(ids, list):
            self.calls.extend(ids)
            return torch.arange(3), torch.eye(3)[:, ids]
        self.calls.append(ids)
        return {ids: 1.0}

    def evaluate(self, predictions, labels, metrics):
        return {key: float(labels.item() == 2) for key in metrics}

    def evaluate_batch(self, ids, predictions, labels, metrics):
        return [self.evaluate(None, label, metrics) for label in labels]


@pytest.fixture
def run_eval(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    package = ModuleType("stark_qa")
    package.load_qa = lambda *args, **kwargs: Queries()
    package.load_skb = lambda dataset: None
    options = ModuleType("stark_qa.tools.args")
    options.load_args = lambda values: values
    options.merge_args = lambda args, defaults: args
    monkeypatch.setitem(sys.modules, "stark_qa", package)
    monkeypatch.setitem(sys.modules, "stark_qa.tools.args", options)
    out = tmp_path / "eval" / "amazon" / "VSS" / "local"

    def run(model, batch, ratio=1.0):
        package.load_model = lambda args, skb: model
        monkeypatch.setattr(sys, "argv", [
            "eval.py", "--save_pred", "--batch_size", str(batch),
            "--emb_model", "local", "--test_ratio", str(ratio),
            "--output_dir", str(tmp_path), "--emb_dir", str(tmp_path / "emb"),
        ])
        runpy.run_path("eval.py", run_name="__main__")
        suffix = "" if ratio == 1.0 else f"_{ratio}"
        return json.loads((out / f"eval_metrics_test{suffix}.json").read_text())

    return run, out / "eval_results_test.csv"


@pytest.mark.parametrize("batch", [0, 2])
def test_resume_split(run_eval, batch):
    run, path = run_eval
    expected = run(Scores(), batch)
    assert expected["mrr"] == pytest.approx(1 / 3)
    cached = pd.read_csv(path)
    cached = cached[cached.idx != 1]
    pd.concat([cached, cached[cached.idx == 2]]).to_csv(path, index=False)
    model = Scores()
    assert run(model, batch) == expected
    assert model.calls == [1]
    assert run(model, batch) == expected
    assert run(model, batch, 0.7)["mrr"] == 0.5
    assert model.calls == [1]
    completed = pd.read_csv(path)
    assert sorted(completed.idx) == [0, 1, 2]
    completed.loc[completed.idx == 2, "mrr"] = float("nan")
    completed.to_csv(path, index=False)
    assert run(model, batch) == expected
    assert model.calls == [1, 2]


def test_interrupted_batch(run_eval):
    run, path = run_eval
    model = Scores()
    model.stop = True
    with pytest.raises(InterruptedError):
        run(model, 2)
    assert len(pd.read_csv(path)) == 2
    resumed = Scores()
    assert run(resumed, 2)["mrr"] == pytest.approx(1 / 3)
    assert len(resumed.calls) == 1
