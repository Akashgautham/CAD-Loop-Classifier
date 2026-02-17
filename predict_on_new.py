import torch
import torch.nn as nn
import numpy as np
import open3d as o3d
import trimesh
import os

# ── IMPORTANT: Use the SAME class as in training ──
from torch_geometric.nn import PointNetConv   # must import this

class SimplePointNetPerPoint(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        
        self.conv1 = PointNetConv(local_nn=nn.Sequential(
            nn.Linear(3 + 3 + 3, 64),   # pos + normal + rel_pos
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU()
        ))
        
        self.conv2 = PointNetConv(local_nn=nn.Sequential(
            nn.Linear(128 + 3, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU()
        ))
        
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, pos, normal, batch):
        x = self.conv1(x=normal, pos=pos, batch=batch)
        x = self.conv2(x=x, pos=pos, batch=batch)
        logits = self.head(x)               # [N, num_classes]
        return logits


# ── Device & Model ───────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SimplePointNetPerPoint(num_classes=3).to(device)

# Load ONLY the weights from the improved training
#   → Do NOT load "simple_model.pth" here
try:
    model.load_state_dict(torch.load("improved_pointnet_model.pth"))
    print("Improved per-point model loaded successfully")
except Exception as e:
    print("Error loading model weights:", e)
    print("Make sure you trained and saved 'improved_pointnet_model.pth' first.")
    exit(1)

model.eval()


# ── Test file ────────────────────────────────────────────────────────────
test_stl = "synthetic_parts/part_015.stl"   # ← change if needed

if not os.path.exists(test_stl):
    print(f"File not found: {test_stl}. Change to another part_xxx.stl")
    exit(1)

print(f"Predicting on: {test_stl}")


# ── Load & prepare point cloud ───────────────────────────────────────────
mesh = trimesh.load(test_stl)
points = mesh.sample(4096)  # same as training

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30)
)
normals = np.asarray(pcd.normals, dtype=np.float32)


# ── Prepare inputs for the model ─────────────────────────────────────────
pos    = torch.from_numpy(points).float().to(device)     # [N, 3]
normal = torch.from_numpy(normals).float().to(device)    # [N, 3]
batch  = torch.zeros(len(points), dtype=torch.long, device=device)


# ── Inference ────────────────────────────────────────────────────────────
with torch.no_grad():
    logits = model(pos, normal, batch)          # [N, 3]
    preds  = logits.argmax(dim=1).cpu().numpy() # [N]


# ── Color by class ───────────────────────────────────────────────────────
colors = np.zeros((len(points), 3))
colors[preds == 0] = [0.0, 0.9, 0.0]   # body   green
colors[preds == 1] = [1.0, 0.0, 0.0]   # boundary   red
colors[preds == 2] = [0.0, 0.0, 1.0]   # hole   blue

pcd.colors = o3d.utility.Vector3dVector(colors)


# ── Save & optional visualize ────────────────────────────────────────────
output_ply = "predicted_part_015_improved.ply"
o3d.io.write_point_cloud(output_ply, pcd)
print(f"Saved predicted point cloud: {output_ply}")

# Uncomment if you want to see it immediately (may block script)
# o3d.visualization.draw_geometries([pcd], window_name="Predicted - Improved Model")