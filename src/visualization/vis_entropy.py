from torch import Tensor

from .color_map import apply_color_map_to_image


def entropy_map(result: Tensor):
    result = (result - result.min()) / (result.max() - result.min())
    return apply_color_map_to_image(result, "turbo")