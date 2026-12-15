"""Inference for the trained PPO actor (pure NumPy, no PyTorch needed)."""
import os
import numpy as np

class PPOPolicy:
    def __init__(self, path):
        d = np.load(path); self.w = [d[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")]
    def __call__(self, ob):
        w1, b1, w2, b2, w3, b3 = self.w
        return int(np.argmax(np.tanh(np.tanh(ob @ w1 + b1) @ w2 + b2) @ w3 + b3))   # 1 = hold in loop, 0 = go

def load_policy(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppo_model.npz")):
    return PPOPolicy(path) if os.path.exists(path) else None
