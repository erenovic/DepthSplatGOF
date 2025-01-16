from torch.utils.data import Dataset

from ..misc.step_tracker import StepTracker
from .dataset_re10k import DatasetRE10k, DatasetRE10kCfg
from .dataset_dl3dv import DatasetDL3DV, DatasetDL3DVCfg
from .dataset_dtu import DatasetDTU, DatasetDTUCfg
from .camera_datasets.camera_dataset_re10k import CameraDatasetRE10k, CameraDatasetRE10kCfg
from .camera_datasets.camera_dataset_dl3dv import CameraDatasetDL3DV, CameraDatasetDL3DVCfg
from .camera_datasets.camera_dataset_scannet import CameraDatasetScannet, CameraDatasetScannetCfg
from .camera_datasets.camera_dataset_scannetpp import CameraDatasetScannetPP, CameraDatasetScannetPPCfg
# from .camera_dataset_dtu import CameraDatasetDTU, CameraDatasetDTUCfg
from .camera_datasets.camera_dataset_tnt import CameraDatasetTNT, CameraDatasetTNTCfg
from .camera_datasets.camera_dataset_dtu_test import CameraDatasetDTUTest, CameraDatasetDTUTestCfg
from .types import Stage
from .view_sampler import get_view_sampler

from .volrecon_dataset_dtu import MVSDataset

DATASETS: dict[str, Dataset] = {
    "re10k": DatasetRE10k,
    "dl3dv": DatasetDL3DV,
    "dtu": DatasetDTU,
    # "dtu": MVSDataset,
    "camera_re10k": CameraDatasetRE10k,
    "camera_dl3dv": CameraDatasetDL3DV,
    "camera_scannet": CameraDatasetScannet,
    "camera_scannetpp": CameraDatasetScannetPP,
    "camera_dtu": CameraDatasetDTUTest,
    "camera_tnt": CameraDatasetTNT,
}


DatasetCfg = (
    DatasetRE10kCfg | 
    DatasetDL3DVCfg | 
    DatasetDTUCfg |
    CameraDatasetRE10kCfg | 
    CameraDatasetDL3DVCfg | 
    CameraDatasetScannetCfg |
    CameraDatasetScannetPPCfg |
    CameraDatasetDTUTestCfg | 
    CameraDatasetTNTCfg
)


def get_dataset(
    cfg: DatasetCfg,
    stage: Stage,
    step_tracker: StepTracker | None,
    set_id: str | None = None,
) -> Dataset:
    view_sampler = get_view_sampler(
        cfg.view_sampler,
        stage,
        cfg.overfit_to_scene is not None,
        cfg.cameras_are_circular,
        step_tracker,
    )
    return DATASETS[cfg.name](cfg=cfg, stage=stage, view_sampler=view_sampler, set_id=set_id)
