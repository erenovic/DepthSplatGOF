
from typing import Dict
from PIL import Image
from numpy.typing import ArrayLike
from pytorch_lightning.loggers import TensorBoardLogger
import numpy as np


class TensorboardLogger(TensorBoardLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def log_image(self, key: str, image: list[ArrayLike], step: int, **kwargs):
        self.experiment.add_image(key, np.transpose(image[0], (2, 0, 1)), step)

    def log_metrics(self, metrics: Dict, step: int):
        for key, value in metrics.items():
            self.experiment.add_scalar(key, value, step)

    def log_histogram(self, key: str, value: ArrayLike, step: int):
        self.experiment.add_histogram(key, value, step)