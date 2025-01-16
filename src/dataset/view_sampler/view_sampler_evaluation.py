import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from dacite import Config, from_dict
from jaxtyping import Float, Int64
from torch import Tensor

from ...evaluation.evaluation_index_generator import IndexEntry
from ...misc.step_tracker import StepTracker
from ..types import Stage
from .view_sampler import ViewSampler


@dataclass
class ViewSamplerEvaluationCfg:
    name: Literal["evaluation"]
    index_path: Path
    num_context_views: int


ctxt_type = Int64[Tensor, " context_view"] | list[str]  # indices for context views
tgt_type = Int64[Tensor, " target_view"] | list[str]  # indices for target views


class ViewSamplerEvaluation(ViewSampler[ViewSamplerEvaluationCfg]):
    index: dict[str, IndexEntry | None]

    def __init__(
        self,
        cfg: ViewSamplerEvaluationCfg,
        stage: Stage,
        is_overfitting: bool,
        cameras_are_circular: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, is_overfitting, cameras_are_circular, step_tracker)

        dacite_config = Config(cast=[tuple])
        with cfg.index_path.open("r") as f:
            self.index = {}

            for k, v in json.load(f).items():
                if v is None:
                    self.index[k] = None
                elif isinstance(v, list):
                    self.index[k] = [from_dict(IndexEntry, _v, dacite_config) for _v in v]
                else:
                    self.index[k] = from_dict(IndexEntry, v, dacite_config)

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"] | None,
        intrinsics: Float[Tensor, "view 3 3"] | None,
        device: torch.device = torch.device("cpu"),
        **kwargs,
    ) -> tuple[ctxt_type, tgt_type] | list[tuple[ctxt_type, tgt_type]]:
        entry = self.index.get(scene)
        if entry is None:
            raise ValueError(f"No indices available for scene {scene}.")

        if isinstance(entry, IndexEntry):
            # Return a list (for Scannet++) if the context and target are not
            # integers. For Scannet++ and Scannet, the indices are the file names
            # because they are not ordered and not starting from 0.
            try:
                context_indices = torch.tensor(entry.context, dtype=torch.int64, device=device)
                target_indices = torch.tensor(entry.target, dtype=torch.int64, device=device)
            except ValueError:
                context_indices = list(entry.context)
                target_indices = list(entry.target)

            return context_indices, target_indices

        elif isinstance(entry, list):
            # TODO: It currently only returns the first element but we need it for multiple
            # iteration reconstruction!
            returns = []

            for _entry in entry:
                try:
                    context_indices = torch.tensor(_entry.context, dtype=torch.int64, device=device)
                    target_indices = torch.tensor(_entry.target, dtype=torch.int64, device=device)
                except ValueError:
                    context_indices = list(_entry.context)
                    target_indices = list(_entry.target)

                return context_indices, target_indices

    @property
    def num_context_views(self) -> int:
        return 0

    @property
    def num_target_views(self) -> int:
        return 0
