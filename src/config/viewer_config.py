
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.dataset.data_module import DatasetCfg


@dataclass
class ViewerCfg:
    scene_dir: Optional[Path]
    sh_degree: int
    dataset: DatasetCfg