from dataclasses import dataclass
from typing import Optional

from src.mesh_evaluation.mesh_evaluator import MeshEvaluationCfg


@dataclass
class MeshingCfg:
    sh_degree: int
    
    model_path: Optional[str]
    ply_path: Optional[str]

    filter_mesh: bool
    texture_mesh: bool
    n_binary_steps: int

    export_gaussians: bool
    extract_all_meshes: bool

    mesh_evaluation_cfg: MeshEvaluationCfg