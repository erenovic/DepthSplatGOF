from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_opacity import LossOpacityRegularization, LossOpacityRegularizationCfgWrapper
from .loss_depth_normal_consistency import LossDepthNormalConsistency, LossDepthNormalConsistencyCfgWrapper
from .loss_depth_distortion import LossDepthDistortionCfgWrapper, LossDepthDistortion
from .loss_smoothness import LossSmoothness, LossSmoothnessCfgWrapper

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossOpacityRegularizationCfgWrapper: LossOpacityRegularization,
    LossDepthNormalConsistencyCfgWrapper: LossDepthNormalConsistency,
    LossDepthDistortionCfgWrapper: LossDepthDistortion,
    LossSmoothnessCfgWrapper: LossSmoothness
}

LossCfgWrapper = (
    LossLpipsCfgWrapper | 
    LossMseCfgWrapper | 
    LossOpacityRegularizationCfgWrapper |
    LossDepthNormalConsistencyCfgWrapper |
    LossDepthDistortionCfgWrapper | 
    LossSmoothnessCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
