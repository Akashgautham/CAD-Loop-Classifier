import torch
import numpy as np
from loop_classifier import (
    extract_features,
    sample_loop_points,
    generate_loop_example
)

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
    
    print("\nRunning evaluation on 100 new synthetic examples...\n")
    
    n_tests = 100
    correct = 0
    total = 0
    uncertain = 0
    outer_correct = 0
    outer_total = 0
    hole_correct = 0
    hole_total = 0
    
    for i in range(n_tests):
        outer, inners = generate_loop_example()
        if outer is None or len(outer) < 10:
            continue
        
        # Test outer
        label_o, conf_o = classify_loop(outer, model, device)
        outer_total += 1
        total += 1
        if label_o == "outer":
            outer_correct += 1
            correct += 1
        elif label_o == "uncertain":
            uncertain += 1
        
        # Test inners
        for inner in inners:
            if len(inner) < 10:
                continue
            label_i, conf_i = classify_loop(inner, model, device)
            hole_total += 1
            total += 1
            if label_i == "hole":
                hole_correct += 1
                correct += 1
            elif label_i == "uncertain":
                uncertain += 1
        
        if (i + 1) % 20 == 0:
            print(f"Processed {i+1}/{n_tests} examples...")
    
    if total == 0:
        print("No valid examples generated. Check generate_loop_example().")
        exit(1)
    
    accuracy = correct / total
    uncertain_rate = uncertain / total
    outer_acc = outer_correct / outer_total if outer_total > 0 else 0
    hole_acc = hole_correct / hole_total if hole_total > 0 else 0
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS (100 synthetic examples)")
    print("="*50)
    print(f"Total loops evaluated: {total}")
    print(f"Accuracy:          {accuracy:.3f} ({correct}/{total})")
    print(f"Outer accuracy:    {outer_acc:.3f} ({outer_correct}/{outer_total})")
    print(f"Hole accuracy:     {hole_acc:.3f} ({hole_correct}/{hole_total})")
    print(f"Uncertain rate:    {uncertain_rate:.3f} ({uncertain}/{total})")
    print("="*50)