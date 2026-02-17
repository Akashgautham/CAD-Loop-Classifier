Loop Classification Solution
- loop_classifier.py: Data generation, feature extraction, model training
- visualize_loops.py: Visualization + prediction in required JSON format
- evaluate.py: Accuracy evaluation on normal cases
- demo_loop_classification.py: Simple inference example

To run:
1. python loop_classifier.py  (train once)
2. python visualize_loops.py  (see loops + predictions)
3. python evaluate.py         (get accuracy)
Requires: build123d, open3d, torch, numpy