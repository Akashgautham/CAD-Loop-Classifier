import torch
import torch.nn as nn
import numpy as np
from loop_classifier import extract_features, sample_loop_points, generate_loop_example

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
        return "uncertain", 0.0
    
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
    
    return label, round(conf, 4)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LoopClassifier().to(device)
    
    try:
        model.load_state_dict(torch.load("loop_classifier.pth"))
        print("Model loaded successfully")
    except Exception as e:
        print("Cannot load model:", e)
        exit(1)
    
    model.eval()
    
    print("\nDemo: Classifying one new random part\n")
    
    outer, inners = generate_loop_example()
    
    if outer is None or len(outer) < 10:
        print("Failed to generate valid example. Try running again.")
    else:
        label_o, conf_o = classify_loop(outer, model, device)
        print(f"Outer loop → {label_o} (confidence {conf_o})")
        
        for i, inner in enumerate(inners, 1):
            if len(inner) < 10:
                continue
            label_i, conf_i = classify_loop(inner, model, device)
            print(f"  Hole {i} → {label_i} (confidence {conf_i})")