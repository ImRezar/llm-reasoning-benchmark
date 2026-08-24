"""
Automatic experiment reproducibility logging.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import subprocess
import torch

from ..experiments import ExperimentResult
from ..utils.environment import collect_environment_metadata

def _repository_root() -> Path | None:
    """
    Locate the Git repository containing the project.
    """

    current_file = Path(__file__).resolve()

    # logging/reproducibility.py
    # -> logging
    # -> llm_reasoning_benchmark
    # -> src
    # -> repository root
    candidate = current_file.parents[3]

    if (candidate / ".git").exists():
        return candidate

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(candidate),
                "rev-parse",
                "--show-toplevel",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        root = result.stdout.strip()

        return Path(root) if root else None

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        return None


def get_git_metadata() -> dict[str, object]:
    """
    Collect Git provenance for the experiment.
    """

    root = _repository_root()

    if root is None:
        return {
            "git_commit": None,
            "git_branch": None,
            "git_dirty": None,
        }

    def run_git(
        *args: str,
    ) -> str | None:

        try:
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    *args,
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            value = result.stdout.strip()

            return value or None

        except (
            subprocess.CalledProcessError,
            FileNotFoundError,
        ):
            return None

    commit = run_git(
        "rev-parse",
        "HEAD",
    )

    branch = run_git(
        "rev-parse",
        "--abbrev-ref",
        "HEAD",
    )

    status = run_git(
        "status",
        "--porcelain",
    )

    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(status),
    }


class ReproducibilityLogger:
    """
    Persist one structured reproducibility record per experiment.

    The logger is intentionally independent from the evaluation
    serializer. It records run provenance even if evaluation output
    serialization changes later.
    """

    def __init__(
        self,
        log_directory: Path | str = "logs",
    ) -> None:

        self.log_directory = Path(
            log_directory
        )

    @staticmethod
    def _git_metadata() -> dict[str, object]:
        """
        Collect Git commit information from the repository.
        """

        metadata: dict[str, object] = {
            "git_commit": None,
            "git_branch": None,
            "git_dirty": None,
        }

        try:
            metadata["git_commit"] = (
                subprocess.check_output(
                    [
                        "git",
                        "rev-parse",
                        "HEAD",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                .strip()
            )
        except (
            subprocess.SubprocessError,
            OSError,
        ):
            pass

        try:
            metadata["git_branch"] = (
                subprocess.check_output(
                    [
                        "git",
                        "branch",
                        "--show-current",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                .strip()
                or None
            )
        except (
            subprocess.SubprocessError,
            OSError,
        ):
            pass

        try:
            status = subprocess.run(
                [
                    "git",
                    "status",
                    "--porcelain",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                check=False,
            )

            metadata["git_dirty"] = bool(
                status.stdout.strip()
            )

        except OSError:
            pass

        return metadata

    @staticmethod
    def _hardware_metadata() -> dict[str, object]:
        """
        Collect execution hardware information.
        """

        cuda_available = (
            torch.cuda.is_available()
        )

        return {
            "cuda_available": cuda_available,
            "cuda_version": torch.version.cuda,
            "gpu_count": (
                torch.cuda.device_count()
            ),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if cuda_available
                else None
            ),
            "gpu_device_capability": (
                torch.cuda.get_device_capability(0)
                if cuda_available
                else None
            ),
            "cpu_count": (
                __import__("os").cpu_count()
            ),
        }

    def build_record(
        self,
        experiment: ExperimentResult,
    ) -> dict[str, Any]:
        """
        Build the complete structured reproducibility record.
        """

        metadata = (
            experiment.metadata or {}
        )

        model_metadata = metadata.get(
            "model_metadata",
            {},
        )

        environment = (
            collect_environment_metadata()
        )

        hardware = (
            self._hardware_metadata()
        )

        git = get_git_metadata()

        execution_timestamp = (
            metadata.get(
                "execution_timestamp",
            )
        )

        record = {
            "experiment_id": metadata.get(
                "experiment_id"
            ),

            "execution_timestamp": (
                execution_timestamp
            ),

            "dataset": experiment.dataset,
            "split": experiment.split,
            "benchmark_size": metadata.get(
                "benchmark_size"
            ),
            "benchmark_dataset": metadata.get(
                "benchmark_dataset"
            ),
            "benchmark_question_ids": metadata.get(
                "benchmark_question_ids"
            ),

            "model": experiment.model,

            "model_revision_requested": (
                model_metadata.get(
                    "model_revision_requested"
                )
                if isinstance(
                    model_metadata,
                    dict,
                )
                else None
            ),

            "model_revision_resolved": (
                model_metadata.get(
                    "model_revision_resolved"
                )
                if isinstance(
                    model_metadata,
                    dict,
                )
                else None
            ),

            "tokenizer_name": (
                model_metadata.get(
                    "tokenizer_name"
                )
                if isinstance(
                    model_metadata,
                    dict,
                )
                else None
            ),

            "tokenizer_revision": (
                model_metadata.get(
                    "tokenizer_revision"
                )
                if isinstance(
                    model_metadata,
                    dict,
                )
                else None
            ),

            "prompting_strategy": (
                experiment.prompting_strategy
            ),
            "inference_strategy": (
                experiment.inference_strategy
            ),

            "prompt_version": metadata.get(
                "prompt_version"
            ),
            "config_file": metadata.get(
                "config_file"
            ),

            "generation": {
                "temperature": metadata.get(
                    "temperature"
                ),
                "top_p": metadata.get(
                    "top_p"
                ),
                "max_new_tokens": metadata.get(
                    "max_new_tokens"
                ),
                "do_sample": metadata.get(
                    "do_sample"
                ),
                "num_samples": metadata.get(
                    "num_samples"
                ),
                "random_seed": metadata.get(
                    "random_seed"
                ),
                "deterministic": metadata.get(
                    "deterministic"
                ),
            },

            "runtime_seconds": (
                experiment.runtime_seconds
            ),

            "num_examples": (
                experiment.num_examples
            ),

            "environment": environment,
            "hardware": hardware,
            "git": git,
        }

        return record

    def log(
        self,
        experiment: ExperimentResult,
    ) -> Path:
        """
        Write the reproducibility record to disk.

        Returns the path of the created log file.
        """

        self.log_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        record = self.build_record(
            experiment
        )

        experiment_id = record.get(
            "experiment_id"
        )

        if not experiment_id:
            raise ValueError(
                "Experiment is missing experiment_id."
            )

        path = (
            self.log_directory
            / f"{experiment_id}.json"
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                record,
                file,
                indent=2,
                ensure_ascii=False,
            )

        return path