import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from build123d import *
from build123d.geometry import Vector, Plane, Axis
from sklearn.model_selection import train_test_split
import math

# ── Helper: sample points uniformly along a wire/edge loop ──────────────────
def sample_loop_points(wire, num_points=128):
    """Sample approximately uniform points along a closed wire"""
    if not wire or len(wire.edges()) == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    
    total_length = sum(e.length for e in wire.edges())
    if total_length == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    
    points = []
    step = total_length / num_points
    
    for edge in wire.edges():
        edge_len = edge.length
        if edge_len == 0:
            continue
        n_samples = max(1, int(round(edge_len / step)))
        ts = np.linspace(0, 1, n_samples + 1)[:-1]  # exclude last to avoid duplicate
        
        for t in ts:
            loc = edge.location_at(t)           # Location object
            vec = loc.position                  # Vector
            points.append([vec.X, vec.Y])       # 2D projection
    
    points = np.array(points, dtype=np.float32)
    
    # Pad or truncate to exact num_points
    if len(points) < num_points:
        last = points[-1] if len(points) > 0 else np.array([0.0, 0.0])
        pad = np.tile(last, (num_points - len(points), 1))
        points = np.vstack([points, pad])
    elif len(points) > num_points:
        points = points[:num_points]
    
    return points


# ── Generate one example: outer + inner loops ───────────────────────────────
def generate_loop_example():
    length = random.uniform(80, 180)
    width = random.uniform(60, 140)
    thickness = random.uniform(8, 30)

    with BuildPart() as part:
        Box(length, width, thickness, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        
        num_holes = random.randint(0, 5)
        for _ in range(num_holes):
            cx = random.uniform(-length*0.4, length*0.4)
            cy = random.uniform(-width*0.4, width*0.4)
            r = random.uniform(6, 18)
            with Locations((cx, cy, 0)):
                Cylinder(r, height=thickness + 10, mode=Mode.SUBTRACT)
    
    # Get top planar face (highest Z)
    faces = [f for f in part.faces() if f.geom_type == GeomType.PLANE]
    if not faces:
        return None, None
    
    top_face = max(faces, key=lambda f: f.center().Z)
    
    outer_wire = top_face.outer_wire()
    if not outer_wire or not outer_wire.edges():
        return None, None
    
    outer_points = sample_loop_points(outer_wire, num_points=128)
    
    inner_points_list = []
    for iw in top_face.inner_wires():
        pts = sample_loop_points(iw, num_points=128)
        if len(pts) > 10:  # skip tiny/degenerate holes
            inner_points_list.append(pts)
    
    return outer_points, inner_points_list


# ── Compute simple rotation-invariant features ──────────────────────────────
def extract_features(points):
    if len(points) < 3:
        return np.zeros(8, dtype=np.float32)
    
    centroid = points.mean(axis=0)
    centered = points - centroid
    
    scale = np.max(np.linalg.norm(centered, axis=1)) + 1e-8
    centered /= scale
    
    # Shoelace formula for area (signed)
    area = 0.5 * np.sum(centered[:-1,0]*centered[1:,1] - centered[1:,0]*centered[:-1,1])
    area = abs(area)
    
    min_xy = centered.min(axis=0)
    max_xy = centered.max(axis=0)
    bb_w = max_xy[0] - min_xy[0]
    bb_h = max_xy[1] - min_xy[1]
    aspect = bb_w / (bb_h + 1e-8)
    
    diffs = np.linalg.norm(centered[1:] - centered[:-1], axis=1)
    perim = np.sum(diffs) + np.linalg.norm(centered[0] - centered[-1])
    compactness = area / (perim**2 + 1e-8)
    
    cov = np.cov(centered.T)
    trace = np.trace(cov)
    det = np.linalg.det(cov)
    inertia_ratio = cov[0,0] / (cov[1,1] + 1e-8) if cov[1,1] > 0 else 1.0
    
    feats = np.array([
        area,
        aspect,
        compactness,
        trace,
        np.sqrt(det + 1e-8),
        inertia_ratio,
        np.mean(centered[:,0]),
        np.mean(centered[:,1])
    ], dtype=np.float32)
    
    return feats


# ── Dataset ─────────────────────────────────────────────────────────────────
class LoopDataset(Dataset):
    def __init__(self, num_examples=500):
        self.samples = []
        self.labels = []
        
        generated = 0
        max_attempts = num_examples * 5  # prevent infinite loop
        
        while generated < num_examples and len(self.samples) < max_attempts:
            outer, inners = generate_loop_example()
            if outer is None or len(outer) < 10:
                continue
                
            feats_outer = extract_features(outer)
            if np.all(feats_outer == 0):
                continue
                
            self.samples.append(feats_outer)
            self.labels.append(0)  # outer
            generated += 1
            
            for inner in inners:
                feats_inner = extract_features(inner)
                if np.all(feats_inner == 0):
                    continue
                self.samples.append(feats_inner)
                self.labels.append(1)  # hole
                generated += 1
            
            if generated % 50 == 0 and generated > 0:
                print(f"Generated {generated} valid loops so far...")
        
        print(f"Final: Generated {len(self.samples)} loop samples ({sum(self.labels)} holes, {len(self.labels)-sum(self.labels)} outers)")


    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.samples[idx]).float(), torch.tensor(self.labels[idx], dtype=torch.long)


# ── Model ───────────────────────────────────────────────────────────────────
class LoopClassifier(nn.Module):
    def __init__(self, input_dim=8, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)


# ── Training ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    dataset = LoopDataset(num_examples=500)
    
    if len(dataset) < 10:
        print("Error: Not enough valid data generated. Try increasing num_examples or check build123d.")
        exit(1)
    
    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
    train_ds = torch.utils.data.Subset(dataset, train_idx)
    val_ds   = torch.utils.data.Subset(dataset, val_idx)
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = LoopClassifier(input_dim=8, num_classes=3).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(50):
        model.train()
        train_loss = 0.0
        num_batches = 0
        
        for feats, lbls in train_loader:
            feats = feats.to(device)
            lbls = lbls.to(device)
            
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            num_batches += 1
        
        avg_loss = train_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1:2d}/50 | Train Loss: {avg_loss:.4f}")
    
    torch.save(model.state_dict(), "loop_classifier.pth")
    print("\nTraining finished. Model saved as loop_classifier.pth")