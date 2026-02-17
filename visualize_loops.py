import open3d as o3d
import numpy as np
import torch
import json
from build123d import *
from build123d.geometry import Vector, Plane, Axis
import random  # ← add this line

# ── Your sample_loop_points function (self-contained)
def sample_loop_points(wire, num_points=64):
    if not wire or len(wire.edges()) == 0:
        return np.zeros((num_points, 2), dtype=np.float64)
    
    total_length = sum(e.length for e in wire.edges())
    if total_length == 0:
        return np.zeros((num_points, 2), dtype=np.float64)
    
    points = []
    step = total_length / num_points
    
    for edge in wire.edges():
        edge_len = edge.length
        if edge_len == 0:
            continue
        n_samples = max(1, int(round(edge_len / step)))
        ts = np.linspace(0, 1, n_samples + 1)[:-1]
        
        for t in ts:
            loc = edge.location_at(t)
            vec = loc.position
            points.append([vec.X, vec.Y])
    
    points = np.array(points, dtype=np.float64)
    
    if len(points) < num_points:
        last = points[-1] if len(points) > 0 else np.array([0.0, 0.0])
        pad = np.tile(last, (num_points - len(points), 1))
        points = np.vstack([points, pad])
    elif len(points) > num_points:
        points = points[:num_points]
    
    return points

# ── Generate a random part with loops
def generate_loop_example():
    length = random.uniform(80, 180)
    width = random.uniform(60, 140)
    thickness = random.uniform(8, 30)

    with BuildPart() as part:
        Box(length, width, thickness, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        num_holes = random.randint(0, 4)
        for _ in range(num_holes):
            cx = random.uniform(-length*0.4, length*0.4)
            cy = random.uniform(-width*0.4, width*0.4)
            r = random.uniform(6, 18)
            with Locations((cx, cy, 0)):
                Cylinder(r, height=thickness + 10, mode=Mode.SUBTRACT)
    
    faces = [f for f in part.faces() if f.geom_type == GeomType.PLANE]
    if not faces:
        return None, None
    
    top_face = max(faces, key=lambda f: f.center().Z)
    outer_wire = top_face.outer_wire()
    if not outer_wire or not outer_wire.edges():
        return None, None
    
    outer_points = sample_loop_points(outer_wire)
    
    inner_points_list = []
    for iw in top_face.inner_wires():
        pts = sample_loop_points(iw)
        if len(pts) > 10:
            inner_points_list.append(pts)
    
    return outer_points, inner_points_list

# ── Helper: 2D → 3D for Open3D
def make_3d(pts_2d):
    if len(pts_2d) == 0:
        return np.empty((0, 3), dtype=np.float64)
    pts_2d = np.asarray(pts_2d, dtype=np.float64)
    return np.column_stack([pts_2d, np.zeros(len(pts_2d), dtype=np.float64)])

# ── Visualize loops
def visualize_loops(outer_points_2d, inner_points_list_2d):
    geometries = []

    # Outer - RED
    outer_3d = make_3d(outer_points_2d)
    if len(outer_3d) > 1:
        outer_line = o3d.geometry.LineSet()
        outer_line.points = o3d.utility.Vector3dVector(outer_3d)
        lines = [[i, i+1] for i in range(len(outer_3d)-1)] + [[len(outer_3d)-1, 0]]
        outer_line.lines = o3d.utility.Vector2iVector(lines)
        outer_line.colors = o3d.utility.Vector3dVector([[1.0, 0.0, 0.0]] * len(lines))
        geometries.append(outer_line)

    # Inner - BLUE
    for idx, inner_2d in enumerate(inner_points_list_2d):
        inner_3d = make_3d(inner_2d)
        if len(inner_3d) > 1:
            inner_line = o3d.geometry.LineSet()
            inner_line.points = o3d.utility.Vector3dVector(inner_3d)
            lines = [[i, i+1] for i in range(len(inner_3d)-1)] + [[len(inner_3d)-1, 0]]
            inner_line.lines = o3d.utility.Vector2iVector(lines)
            inner_line.colors = o3d.utility.Vector3dVector([[0.0, 0.0, 1.0]] * len(lines))
            geometries.append(inner_line)

    if not geometries:
        print("No valid loops to show.")
        return

    print(f"Visualizing RED outer + {len(inner_points_list_2d)} BLUE holes")
    o3d.visualization.draw_geometries(geometries, window_name="Loops: Red = Outer, Blue = Holes")

# ── Model prediction (exact output format)
class LoopClassifier(torch.nn.Module):
    def __init__(self, input_dim=8, num_classes=3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 64),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(64),
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(128),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(64),
            torch.nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

def classify_loop(points_2d, model, device, threshold=0.65):
    if len(points_2d) < 3:
        return {"classification": "uncertain", "confidence": 0.0}
    
    # Compute features (copy your extract_features logic here)
    centroid = points_2d.mean(axis=0)
    centered = points_2d - centroid
    scale = np.max(np.linalg.norm(centered, axis=1)) + 1e-8
    centered /= scale
    
    area = 0.5 * np.abs(np.sum(centered[:-1,0]*centered[1:,1] - centered[1:,0]*centered[:-1,1]))
    min_xy = centered.min(axis=0)
    max_xy = centered.max(axis=0)
    bb_w = max_xy[0] - min_xy[0]
    bb_h = max_xy[1] - min_xy[1]
    aspect = bb_w / (bb_h + 1e-8)
    perim = np.sum(np.linalg.norm(centered[1:] - centered[:-1], axis=1)) + np.linalg.norm(centered[0] - centered[-1])
    compactness = area / (perim**2 + 1e-8)
    cov = np.cov(centered.T)
    trace = np.trace(cov)
    det = np.linalg.det(cov)
    inertia_ratio = cov[0,0] / (cov[1,1] + 1e-8) if cov[1,1] > 0 else 1.0
    
    feats = np.array([
        area, aspect, compactness, trace, np.sqrt(det + 1e-8), inertia_ratio,
        np.mean(centered[:,0]), np.mean(centered[:,1])
    ], dtype=np.float32).reshape(1, -1)
    
    feats_tensor = torch.from_numpy(feats).float().to(device)
    
    with torch.no_grad():
        logits = model(feats_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred = torch.max(probs, dim=0)
        conf = conf.item()
        pred = pred.item()
        
        if conf >= threshold:
            classification = "outer" if pred == 0 else "hole"
        else:
            classification = "uncertain"
    
    return {
        "classification": classification,
        "confidence": round(conf, 4)
    }

if __name__ == "__main__":
    print("Generating random CAD face...\n")
    outer_pts, inner_pts_list = generate_loop_example()
    
    if outer_pts is None or len(outer_pts) == 0:
        print("Generation failed — run again.")
    else:
        # Visualize
        visualize_loops(outer_pts, inner_pts_list)
        
        # Load model and predict
        device = torch.device("cpu")
        model = LoopClassifier().to(device)
        try:
            model.load_state_dict(torch.load("loop_classifier.pth"))
            print("\nModel loaded. Predictions for the loops you just saw:")
        except Exception as e:
            print("\nCannot load model:", e)
            print("Run loop_classifier.py first to train and save the model.")
            exit()
        
        model.eval()
        
        # Outer loop prediction
        outer_pred = classify_loop(outer_pts, model, device)
        print("\nOuter loop (RED):")
        print(json.dumps(outer_pred, indent=2))
        
        # Inner loops (holes)
        for i, inner_pts in enumerate(inner_pts_list, 1):
            inner_pred = classify_loop(inner_pts, model, device)
            print(f"\nInner loop {i} (BLUE - hole):")
            print(json.dumps(inner_pred, indent=2))