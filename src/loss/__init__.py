from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_mask import LossMaskRegularization, LossMaskRegularizationCfgWrapper
from .loss_depth_normal_consistency import LossDepthNormalConsistency, LossDepthNormalConsistencyCfgWrapper

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossMaskRegularizationCfgWrapper: LossMaskRegularization,
    LossDepthNormalConsistencyCfgWrapper: LossDepthNormalConsistency,
}

LossCfgWrapper = (
    LossLpipsCfgWrapper | 
    LossMseCfgWrapper | 
    LossMaskRegularizationCfgWrapper |
    LossDepthNormalConsistencyCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
