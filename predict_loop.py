import torch
import torch.nn as nn
import numpy as np
from build123d import *
from loop_classifier import extract_features, sample_loop_points  # import your functions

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


def classify_loop(points: np.ndarray, model, device, threshold=0.65):
    if len(points) < 3:
        return {"classification": "uncertain", "confidence": 0.0}
    
    feats = extract_features(points)
    feats_tensor = torch.from_numpy(feats).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(feats_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        conf, pred = torch.max(probs, dim=0)
        conf = conf.item()
        pred = pred.item()
        
        if conf >= threshold:
            label = "outer" if pred == 0 else "hole"
        else:
            label = "uncertain"
    
    return {
        "classification": label,
        "confidence": round(conf, 4)
    }


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopClassifier().to(device)
    
    try:
        model.load_state_dict(torch.load("loop_classifier.pth"))
        print("Model loaded successfully")
    except Exception as e:
        print("Error loading model:", e)
        exit(1)
    
    model.eval()
    
    print("\n=== Testing on a fresh synthetic example ===\n")
    
    # Generate one new test part
    with BuildPart() as part:
        Box(120, 100, 20, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        with Locations((30, 20, 0)):
            Cylinder(12, 40, mode=Mode.SUBTRACT)     # hole 1
        with Locations((-25, -15, 0)):
            Cylinder(8, 40, mode=Mode.SUBTRACT)      # hole 2
    
    # Get top face
    faces = [f for f in part.faces() if f.geom_type == GeomType.PLANE]
    if not faces:
        print("No planar face found — generation failed")
        exit(1)
    
    top_face = max(faces, key=lambda f: f.center().Z)
    
    # Outer
    outer_pts = sample_loop_points(top_face.outer_wire(), 128)
    print("Outer loop prediction:")
    print(classify_loop(outer_pts, model, device))
    
    # Inner loops
    inners = top_face.inner_wires()
    for i, iw in enumerate(inners):
        inner_pts = sample_loop_points(iw, 128)
        print(f"\nInner loop {i+1}:")
        print(classify_loop(inner_pts, model, device))