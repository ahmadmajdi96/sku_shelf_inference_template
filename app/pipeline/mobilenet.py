from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
import timm


class LitClassifier(pl.LightningModule):
    def __init__(
        self,
        backbone: str,
        num_classes: int,
        pretrained: bool,
        lr: float,
        weight_decay: float,
        optimizer: str,
        scheduler: str,
        warmup_epochs: int,
        label_smoothing: float,
        dropout: float,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.net = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
