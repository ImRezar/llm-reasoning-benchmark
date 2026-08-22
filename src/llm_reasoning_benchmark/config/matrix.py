"""
Machine-readable experiment matrix loader and validator.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml


@dataclass(
    frozen=True,
    slots=True,
)
class MatrixModelSpec:

    id: str
    model: str
    selection_status: str


@dataclass(
    frozen=True,
    slots=True,
)
class MatrixDatasetSpec:

    id: str
    domain: str
    dataset_class: str
    split: str | None


@dataclass(
    frozen=True,
    slots=True,
)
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

    models: list[
        MatrixModelSpec
    ]

    datasets: list[
        MatrixDatasetSpec
    ]

    depth_breadth_ablation: dict[
        str,
        Any,
    ]

    def iter_cells(
        self,
    ) -> Iterator[
        ExperimentCell
    ]:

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
    def candidate_cell_count(
        self,
    ) -> int:

        return (
            len(self.models)
            * len(self.methods)
            * len(self.datasets)
        )


def load_experiment_matrix(
    path: str | Path,
) -> ExperimentMatrix:

    path = Path(path)

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = yaml.safe_load(file)

    methods = [
        str(item)
        for item in data["methods"]
    ]

    models: list[
        MatrixModelSpec
    ] = []

    for item in data["models"]["primary"]:

        if "model" in item:

            models.append(
                MatrixModelSpec(
                    id=str(
                        item["id"]
                    ),
                    model=str(
                        item["model"]
                    ),
                    selection_status=str(
                        item[
                            "selection_status"
                        ]
                    ),
                )
            )

        else:

            for candidate in item.get(
                "candidates",
                [],
            ):

                models.append(
                    MatrixModelSpec(
                        id=(
                            f"{item['id']}_"
                            f"{candidate['size_b']}b"
                        ),
                        model=str(
                            candidate[
                                "model"
                            ]
                        ),
                        selection_status=(
                            "candidate"
                        ),
                    )
                )

    datasets = [
        MatrixDatasetSpec(
            id=str(
                item["id"]
            ),
            domain=str(
                item["domain"]
            ),
            dataset_class=str(
                item["dataset_class"]
            ),
            split=(
                None
                if item.get("split") is None
                else str(item["split"])
            ),
        )
        for item in data["subsets"]
    ]

    if (
        len(methods)
        != len(set(methods))
    ):

        raise ValueError(
            "Experiment matrix contains "
            "duplicate methods."
        )

    dataset_ids = [
        item.id
        for item in datasets
    ]

    if (
        len(dataset_ids)
        != len(set(dataset_ids))
    ):

        raise ValueError(
            "Experiment matrix contains "
            "duplicate datasets."
        )

    model_ids = [
        item.id
        for item in models
    ]

    if (
        len(model_ids)
        != len(set(model_ids))
    ):

        raise ValueError(
            "Experiment matrix contains "
            "duplicate model IDs."
        )

    benchmark = dict(
        data["benchmark"]
    )

    if benchmark[
        "size_per_dataset"
    ] != 80:

        raise ValueError(
            "The current matrix must use "
            "80 examples per dataset."
        )

    if (
        benchmark[
            "examples_per_domain"
        ] != 240
    ):

        raise ValueError(
            "The current matrix must use "
            "240 examples per domain."
        )

    if (
        benchmark["total_examples"]
        != 720
    ):

        raise ValueError(
            "The current matrix must contain "
            "720 examples in total."
        )

    return ExperimentMatrix(
        version=int(
            data["version"]
        ),
        status=str(
            data["status"]
        ),
        benchmark=benchmark,
        methods=methods,
        models=models,
        datasets=datasets,
        depth_breadth_ablation=dict(
            data[
                "depth_breadth_ablation"
            ]
        ),
    )