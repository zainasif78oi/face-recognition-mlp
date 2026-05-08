import numpy as np
import os
from PIL import Image

ROOT = "face_dataset"
CLASSES = ["p1", "p2", "p3", "p4", "p5"]
TEST_FOLDER = os.path.join(ROOT, "test_images")
PIC_SHAPE = (48, 48)
FLAT_DIM = PIC_SHAPE[0] * PIC_SHAPE[1]
NUM_CLASSES = len(CLASSES)
NODES = [FLAT_DIM, 128, 64, NUM_CLASSES]
LR = 0.01
EPOCHS = 200
BATCH = 16

def fetch_image(path):
    im = Image.open(path).convert("L").resize(PIC_SHAPE)
    return np.array(im, dtype=np.float64).flatten()

def preprocess(vec):
    lo, hi = vec.min(), vec.max()
    vec = vec if hi == lo else (vec - lo) / (hi - lo)
    return (vec - vec.mean()) / (vec.std() + 1e-8)

def collect_data():
    data, targets = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(ROOT, cls)
        for fn in sorted(os.listdir(folder)):
            fp = os.path.join(folder, fn)
            try:
                data.append(preprocess(fetch_image(fp)))
                targets.append(idx)
            except Exception:
                pass
    return np.array(data), np.array(targets)

def to_onehot(arr):
    out = np.zeros((len(arr), NUM_CLASSES))
    out[np.arange(len(arr)), arr] = 1.0
    return out

def relu(z):
    return np.maximum(0, z)

def relu_d(z):
    return (z > 0).astype(float)

def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def init_params():
    np.random.seed(42)
    P = {}
    for i in range(len(NODES) - 1):
        P[f"W{i}"] = np.random.randn(NODES[i], NODES[i+1]) * np.sqrt(2.0 / NODES[i])
        P[f"b{i}"] = np.zeros((1, NODES[i+1]))
    return P

def forward(X, P):
    store = {"A0": X}
    cur = X
    for i in range(len(NODES) - 2):
        Z = cur @ P[f"W{i}"] + P[f"b{i}"]
        store[f"Z{i}"] = Z
        cur = relu(Z)
        store[f"A{i+1}"] = cur
    Z_out = cur @ P[f"W{len(NODES)-2}"] + P[f"b{len(NODES)-2}"]
    probs = softmax(Z_out)
    store["probs"] = probs
    return probs, store

def backward(X, y_hot, P, store):
    n = X.shape[0]
    last = len(NODES) - 2
    grads = {}
    delta = (store["probs"] - y_hot) / n
    for i in range(last, -1, -1):
        grads[f"dW{i}"] = store[f"A{i}"].T @ delta
        grads[f"db{i}"] = delta.sum(axis=0, keepdims=True)
        if i > 0:
            delta = (delta @ P[f"W{i}"].T) * relu_d(store[f"Z{i-1}"])
    return grads

def normalize(X, mu=None, sd=None):
    if mu is None:
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    return (X - mu) / sd, mu, sd

def train(X, y, P):
    y_hot = to_onehot(y)
    for ep in range(1, EPOCHS + 1):
        idx = np.random.permutation(len(X))
        for s in range(0, len(X), BATCH):
            Xb = X[idx[s:s+BATCH]]
            yb = y_hot[idx[s:s+BATCH]]
            _, store = forward(Xb, P)
            grads = backward(Xb, yb, P, store)
            for i in range(len(NODES) - 1):
                P[f"W{i}"] -= LR * grads[f"dW{i}"]
                P[f"b{i}"] -= LR * grads[f"db{i}"]
        if ep % 50 == 0:
            probs_all, _ = forward(X, P)
            loss = -np.mean((y_hot * np.log(np.clip(probs_all, 1e-12, 1))).sum(axis=1))
            acc = (np.argmax(probs_all, axis=1) == y).mean() * 100
            print(f"Epoch {ep}/{EPOCHS}  Loss: {loss:.4f}  Acc: {acc:.1f}%")
    return P

def run_single(path, P, mu, sd):
    if not os.path.exists(path):
        print("File not found.")
        return
    vec = preprocess(fetch_image(path)).reshape(1, -1)
    vec, _, _ = normalize(vec, mu, sd)
    probs, _ = forward(vec, P)
    cls = int(np.argmax(probs))
    conf = float(probs[0, cls]) * 100
    print(f"\nImage  : {os.path.basename(path)}")
    print(f"Person : {CLASSES[cls]}")
    print(f"Conf   : {conf:.1f}%")

def run_all(P, mu, sd):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".pgm"}
    files = [f for f in os.listdir(TEST_FOLDER)
             if os.path.splitext(f)[1].lower() in exts]
    if not files:
        print("No images found in test_images folder.")
        return
    print()
    for fn in sorted(files):
        try:
            vec = preprocess(fetch_image(os.path.join(TEST_FOLDER, fn))).reshape(1, -1)
            vec, _, _ = normalize(vec, mu, sd)
            probs, _ = forward(vec, P)
            cls = int(np.argmax(probs))
            conf = float(probs[0, cls]) * 100
            print(f"{fn:<25} -> {CLASSES[cls]}  ({conf:.1f}%)")
        except Exception as ex:
            print(f"{fn:<25} -> Error: {ex}")

def main():
    print("Loading data...")
    X_raw, y = collect_data()
    X, mu, sd = normalize(X_raw)
    print(f"{len(X)} images loaded\n")

    P = init_params()
    train(X, y, P)

    print("\n1 - Test a single image")
    print("2 - Test all images in test_images folder")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        path = input("Enter image path: ").strip()
        run_single(path, P, mu, sd)
    else:
        run_all(P, mu, sd)

if __name__ == "__main__":
    main()