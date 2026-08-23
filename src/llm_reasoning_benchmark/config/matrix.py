"""Machine-readable experiment matrix utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml


@dataclass(frozen=True, slots=True)
class MatrixModelSpec:
    id: str
    model: str
    group: str
    selection_status: str | None


@dataclass(frozen=True, slots=True)
class MatrixDatasetSpec:
    id: str
    domain: str
    dataset_class: str
    split: str | None
    pool_policy: str | None
    world_assumption: str | None


@dataclass(frozen=True, slots=True)
class ExperimentCell:
    model_id: str
    model: str
    method: str
    dataset: str
    domain: str
    split: str | None


@dataclass(slots=True)
class ExperimentMatrix:
    version: int
    status: str
    benchmark: dict[str, Any]
    methods: list[str]
    models: list[MatrixModelSpec]
    datasets: list[MatrixDatasetSpec]
    reasoning_budget_sensitivity: dict[str, Any]
    ablation_depth_vs_breadth: dict[str, Any]

    def iter_cells(self) -> Iterator[ExperimentCell]:
        for model in self.models:
            for method in self.methods:
                for dataset in self.datasets:
                    yield ExperimentCell(
                        model_id=model.id,
                        model=model.model,
                        method=method,
                        dataset=dataset.id,
                        domain=dataset.domain,
                        split=dataset.split,
                    )

    @property
    def cell_count(self) -> int:
        return (
            len(self.models)
            * len(self.methods)
            * len(self.datasets)
        )


def load_experiment_matrix(path: str | Path) -> ExperimentMatrix:
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    methods = [str(method) for method in data["methods"]]

    models: list[MatrixModelSpec] = []
    for group, entries in data["models"].items():
        for item in entries:
            models.append(
                MatrixModelSpec(
                    id=str(item["id"]),
                    model=str(item["model"]),
                    group=str(group),
                    selection_status=(
                        str(item["selection_status"])
                        if item.get("selection_status") is not None
                        else None
                    ),
                )
            )

    datasets = [
        MatrixDatasetSpec(
            id=str(item["id"]),
            domain=str(item["domain"]),
            dataset_class=str(item["dataset_class"]),
            split=(
                None
                if item.get("split") is None
                else str(item["split"])
            ),
            pool_policy=(
                str(item["pool_policy"])
                if item.get("pool_policy") is not None
                else None
            ),
            world_assumption=(
                str(item["world_assumption"])
                if item.get("world_assumption") is not None
                else None
            ),
        )
        for item in data["subsets"]
    ]

    method_ids = set(methods)
    if len(method_ids) != len(methods):
        raise ValueError("Experiment matrix contains duplicate methods.")

    model_ids = [model.id for model in models]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Experiment matrix contains duplicate model IDs.")

    dataset_ids = [dataset.id for dataset in datasets]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("Experiment matrix contains duplicate dataset IDs.")

    benchmark = dict(data["benchmark"])
    if benchmark["size_per_dataset"] != 80:
        raise ValueError("Matrix must define 80 examples per dataset.")
    if benchmark["examples_per_domain"] != 240:
        raise ValueError("Matrix must define 240 examples per domain.")
    if benchmark["total_examples"] != 720:
        raise ValueError("Matrix must define 720 examples in total.")

    return ExperimentMatrix(
        version=int(data["version"]),
        status=str(data["status"]),
        benchmark=benchmark,
        methods=methods,
        models=models,
        datasets=datasets,
        reasoning_budget_sensitivity=dict(
            data["reasoning_budget_sensitivity"]
        ),
        ablation_depth_vs_breadth=dict(
            data["ablation_depth_vs_breadth"]
        ),
    )
