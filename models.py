import torch
import torch.nn as nn
from torch_geometric.nn import PointNetConv

class SimplePointNetPerPoint(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        
        # Layer 1: local aggregation using PointNetConv
        self.conv1 = PointNetConv(local_nn=nn.Sequential(
            nn.Linear(3 + 3 + 3, 64),   # pos(3) + normal(3) + rel_pos(3)
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU()
        ))
        
        # Layer 2: more context
        self.conv2 = PointNetConv(local_nn=nn.Sequential(
            nn.Linear(128 + 3, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU()
        ))
        
        # Per-point classification head
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, pos, normal, batch):
        # pos:     [N, 3]
        # normal:  [N, 3]
        # batch:   [N]  (all zeros since batch_size=1)
        
        x = self.conv1(x=normal, pos=pos, batch=batch)
        x = self.conv2(x=x, pos=pos, batch=batch)
        logits = self.head(x)           # [N, num_classes]
        return logits