from .loss import Loss
from .loss_lpips import LossLpips, LossLpipsCfgWrapper
from .loss_mse import LossMse, LossMseCfgWrapper
from .loss_opacity import LossOpacityRegularization, LossOpacityRegularizationCfgWrapper
from .loss_depth_normal_consistency import LossDepthNormalConsistency, LossDepthNormalConsistencyCfgWrapper
from .loss_depth_distortion import LossDepthDistortionCfgWrapper, LossDepthDistortion
from .loss_smoothness import LossSmoothness, LossSmoothnessCfgWrapper
from .loss_depth_predictor_teacher import LossDepthPredictorTeacher, LossDepthPredictorTeacherCfgWrapper
from .loss_depth import LossDepth, LossDepthCfgWrapper
from .loss_sdf_reg import LossSDFRegularization, LossSDFRegularizationCfgWrapper

LOSSES = {
    LossLpipsCfgWrapper: LossLpips,
    LossMseCfgWrapper: LossMse,
    LossOpacityRegularizationCfgWrapper: LossOpacityRegularization,
    LossDepthNormalConsistencyCfgWrapper: LossDepthNormalConsistency,
    LossDepthDistortionCfgWrapper: LossDepthDistortion,
    LossSmoothnessCfgWrapper: LossSmoothness,
    LossDepthPredictorTeacherCfgWrapper: LossDepthPredictorTeacher,
    LossDepthCfgWrapper: LossDepth,
    LossSDFRegularizationCfgWrapper: LossSDFRegularization
}

LossCfgWrapper = (
    LossLpipsCfgWrapper | 
    LossMseCfgWrapper | 
    LossOpacityRegularizationCfgWrapper |
    LossDepthNormalConsistencyCfgWrapper |
    LossDepthDistortionCfgWrapper | 
    LossSmoothnessCfgWrapper |
    LossDepthPredictorTeacherCfgWrapper |
    LossDepthCfgWrapper |
    LossSDFRegularizationCfgWrapper
)


def get_losses(cfgs: list[LossCfgWrapper]) -> list[Loss]:
    return [LOSSES[type(cfg)](cfg) for cfg in cfgs]
