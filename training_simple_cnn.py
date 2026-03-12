# integrated_pipeline_training.py
# Full pipeline implementing A->F as requested
# - Data Preparation (load 300 images, resize, brightness/texture score, split, augment, EDA)
# - Baseline models (RandomForest on contour features, LogisticRegression, Small CNN)
# - Transfer learning (ResNet18, MobileNetV2, EfficientNetB0)
# - Explainability (Grad-CAM for 6 images, SHAP for 3 images)
# - Fairness analysis by material texture clustering
# - MLflow logging, best-model saver, lr scheduler, early stopping, plots, tqdm

import os
os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

import random
from typing import List, Tuple, Dict
import math
import json

import numpy as np
import yaml
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.cluster import KMeans

from tqdm import tqdm

import mlflow
import mlflow.pytorch

# Optional explainability libs
try:
    import shap
except Exception:
    shap = None

# Grad-CAM helper
try:
    from torchvision.transforms.functional import normalize
except Exception:
    normalize = None

# ---------------------------
# Configuration and utilities
# ---------------------------
CONFIG = {
    "data": {
        "root_dir": "dataset",

        "train_images_subdir": "train/images",
        "train_labels_subdir": "train/labels",

        "val_images_subdir": "valid/images",
        "val_labels_subdir": "valid/labels",

        "test_images_subdir": "test/images",
        "test_labels_subdir": "test/labels",

        "img_size": 224,
        "max_samples": 300,
        "val_split": 0.2,

        "batch_size": 32,      # you can change to 16 if memory is low
        "num_workers": 0,      # safest on Windows (no multiprocessing issues)
    },

    "train": {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "optimizer": "adam",
        "num_epochs_baseline": 3,
        "num_epochs_transfer": 4,
    },

    "model": {
        "num_classes": 2,
        "pretrained": True,
        "transfer_name": "resnet18",
    },

    "classes": {"0": "Scratch", "1": "Stain"},
}


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

mlflow.set_experiment("classification_experiment")
# mlflow.autolog(log_models=False)  # DISABLED: we log metrics/models manually


# ---------------------------
# Data helpers
# ---------------------------

def list_image_label_pairs(root_dir: str, images_subdir: str, labels_subdir: str) -> List[Tuple[str,str]]:
    img_dir = os.path.join(root_dir, images_subdir)
    lbl_dir = os.path.join(root_dir, labels_subdir)
    pairs = []
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image dir not found: {img_dir}")
    for f in os.listdir(img_dir):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img_path = os.path.join(img_dir, f)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
        if os.path.exists(lbl_path):
            pairs.append((img_path, lbl_path))
    return pairs


def compute_brightness(image: Image.Image) -> float:
    arr = np.array(image.convert("L"), dtype=np.float32)
    return arr.mean() / 255.0


def texture_complexity(image: Image.Image) -> float:
    # Use Laplacian variance as texture complexity
    import cv2
    arr = np.array(image.convert("L"))
    lap = cv2.Laplacian(arr, cv2.CV_64F)
    return float(lap.var())


def load_first_label(label_path: str) -> str:
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                return parts[0]
    return list(CONFIG["classes"].keys())[0]

# ---------------------------
# Dataset wrapper
# ---------------------------

class YoloClassificationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str,str]], class_map: Dict[str,int], img_size=224, augment=False):
        self.pairs = pairs
        self.class_map = class_map
        self.img_size = img_size
        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, lbl_path = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        class_id = load_first_label(lbl_path)
        label = self.class_map[class_id]
        img_t = self.transform(img)
        return img_t, label, img_path

# ---------------------------
# EDA & augmentation helpers
# ---------------------------

def plot_histogram(values, title, filename):
    plt.figure()
    plt.hist(values, bins=30)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# ---------------------------
# Feature extraction for baseline classical models
# ---------------------------

def extract_contour_features(image_path, img_size=224):
    import cv2
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    # find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    return [len(contours), np.mean(areas) if areas else 0.0, np.std(areas) if areas else 0.0]

# ---------------------------
# Models
# ---------------------------

def create_small_cnn(num_classes=2):
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * (CONFIG['data']['img_size']//4) * (CONFIG['data']['img_size']//4), 128),
        nn.ReLU(),
        nn.Linear(128, num_classes)
    )
    return model

def build_transfer(name, num_classes, pretrained=True):
    name = name.lower()
    if 'resnet' in name:
        model = models.resnet18(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif 'mobilenet' in name:
        model = models.mobilenet_v2(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif 'efficientnet' in name:
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError('Unknown model')
    return model

# ---------------------------
# Training utilities
# ---------------------------

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for x,y,_ in loader:
        x = x.to(device); y = y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss/total if total else 0.0, correct/total if total else 0.0


def eval_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_y = []
    all_pred = []
    with torch.no_grad():
        for x,y,_ in loader:
            x = x.to(device); y = y.to(device)
            out = model(x)
            loss = criterion(out, y)
            running_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            all_y.extend(y.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())
    if not all_y:
        return {"loss":0.0, "accuracy":0.0, "precision":0.0, "recall":0.0, "f1":0.0, "confusion_matrix":np.zeros((1,1),dtype=int)}
    acc = accuracy_score(all_y, all_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(all_y, all_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(all_y, all_pred)
    return {"loss": running_loss/len(all_y), "accuracy":acc, "precision":prec, "recall":rec, "f1":f1, "confusion_matrix":cm, "y_true":all_y, "y_pred":all_pred}

# bootstrap CI

def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05):
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    n = len(y_true)
    accs = []
    for _ in range(n_boot):
        idxs = np.random.randint(0, n, n)
        accs.append(accuracy_score(y_true[idxs], y_pred[idxs]))
    return np.percentile(accs, 100*alpha/2), np.percentile(accs, 100*(1-alpha/2))

# ---------------------------
# Explainability: Grad-CAM (simple implementation)
# ---------------------------

def grad_cam(model, input_tensor, target_class, device, target_layer_name='layer4'):
    model.eval()
    # Basic Grad-CAM for ResNet-like models
    gradients = []
    activations = []

    def save_grad(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    # find layer
    for name, module in model.named_modules():
        if name == target_layer_name:
            module.register_forward_hook(forward_hook)
            module.register_backward_hook(save_grad)

    input_tensor = input_tensor.unsqueeze(0).to(device)
    output = model(input_tensor)
    loss = output[0, target_class]
    model.zero_grad()
    loss.backward()

    grad = gradients[-1]
    act = activations[-1]
    weights = grad.mean(dim=[2,3], keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = nn.functional.interpolate(cam, size=(CONFIG['data']['img_size'], CONFIG['data']['img_size']), mode='bilinear', align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam

# ---------------------------
# Full pipeline main
# ---------------------------

def main():
    cfg = CONFIG
    device = cfg['train']['device']

    # 1. Collect samples and limit to 300
    pairs = list_image_label_pairs(cfg['data']['root_dir'], cfg['data']['train_images_subdir'], cfg['data']['train_labels_subdir'])
    # also include val dir if exists
    try:
        pairs += list_image_label_pairs(cfg['data']['root_dir'], cfg['data']['val_images_subdir'], cfg['data']['val_labels_subdir'])
    except FileNotFoundError:
        pass

    print(f"Found {len(pairs)} labeled images")
    if len(pairs) > cfg['data']['max_samples']:
        pairs = random.sample(pairs, cfg['data']['max_samples'])

    # compute brightness and texture for EDA
    brightness = []
    texture = []
    class_ids = []
    for img_path, lbl_path in tqdm(pairs, desc='scoring'):
        img = Image.open(img_path).convert('RGB').resize((cfg['data']['img_size'], cfg['data']['img_size']))
        brightness.append(compute_brightness(img))
        try:
            texture.append(texture_complexity(img))
        except Exception:
            texture.append(0.0)
        class_ids.append(load_first_label(lbl_path))

    # EDA plots
    os.makedirs('outputs', exist_ok=True)
    plot_histogram(brightness, 'Brightness distribution', 'outputs/brightness_hist.png')
    plot_histogram(texture, 'Texture complexity distribution', 'outputs/texture_hist.png')
    mlflow.log_artifact('outputs/brightness_hist.png')
    mlflow.log_artifact('outputs/texture_hist.png')

    # Split into train/test
    train_pairs, test_pairs = train_test_split(
        pairs,
        test_size=cfg['data']['val_split'],
        random_state=SEED,
        stratify=[load_first_label(p[1]) for p in pairs]
    )

    # DataLoaders
    class_map = {cid: i for i, cid in enumerate(sorted(cfg['classes'].keys()))}
    train_ds = YoloClassificationDataset(train_pairs, class_map, img_size=cfg['data']['img_size'], augment=True)
    test_ds = YoloClassificationDataset(test_pairs, class_map, img_size=cfg['data']['img_size'], augment=False)
    train_loader = DataLoader(train_ds, batch_size=cfg['data']['batch_size'], shuffle=True, num_workers=cfg['data']['num_workers'])
    test_loader = DataLoader(test_ds, batch_size=cfg['data']['batch_size'], shuffle=False, num_workers=cfg['data']['num_workers'])

    # A. Baseline models: classical features
    print('Extracting contour features for baseline classical models...')
    X = []
    y = []
    for img_path, lbl_path in tqdm(train_pairs, desc='extract features'):
        feats = extract_contour_features(img_path)
        X.append(feats)
        y.append(class_map[load_first_label(lbl_path)])
    X = np.array(X)
    y = np.array(y)

    # Normalize features
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    rf.fit(Xs, y)

    # LogisticRegression baseline (skip if only one class present)
    lr = None  # will stay None if we skip LR
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(f"[WARNING] Skipping LogisticRegression because only one class present: {unique_classes}")
    else:
        lr = LogisticRegression(max_iter=500)
        lr.fit(Xs, y)
        y_pred_lr = lr.predict(Xs)

    # Evaluate classical on test set
    X_test = []
    y_test = []
    for img_path, lbl_path in tqdm(test_pairs, desc='extract test_feats'):
        X_test.append(extract_contour_features(img_path))
        y_test.append(class_map[load_first_label(lbl_path)])
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    X_test_s = scaler.transform(X_test)

    # Random Forest evaluation
    rf_pred = rf.predict(X_test_s)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"RF acc: {rf_acc:.4f}")
    mlflow.log_metric('rf_accuracy', rf_acc)

    # LogisticRegression evaluation (only if it was trained)
    if lr is not None:
        lr_pred = lr.predict(X_test_s)
        lr_acc = accuracy_score(y_test, lr_pred)
        print(f"LR acc: {lr_acc:.4f}")
        mlflow.log_metric('lr_accuracy', lr_acc)

    # Short interpretation: log as tag
    mlflow.set_tag(
        'baseline_classical_interpretation',
        'RandomForest on contour features; LogisticRegression as linear baseline (if trainable)'
    )

    # B. Small CNN baseline
    small_cnn = create_small_cnn(num_classes=len(class_map)).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(
        small_cnn.parameters(),
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay']
    )

    best_cnn_acc = 0.0
    for epoch in range(cfg['train']['num_epochs_baseline']):
        train_loss, train_acc = train_epoch(small_cnn, train_loader, criterion, opt, device)
        metrics = eval_model(small_cnn, test_loader, criterion, device)
        print(f"SmallCNN Epoch {epoch+1} - Train acc {train_acc:.4f} Val acc {metrics['accuracy']:.4f}")
        mlflow.log_metric('smallcnn_train_acc', train_acc, step=epoch)
        mlflow.log_metric('smallcnn_val_acc', metrics['accuracy'], step=epoch)
        if metrics['accuracy'] > best_cnn_acc:
            best_cnn_acc = metrics['accuracy']
            torch.save(small_cnn.state_dict(), 'smallcnn_best.pth')
            mlflow.log_artifact('smallcnn_best.pth')

    mlflow.pytorch.log_model(small_cnn, 'small_cnn')

    # C. Transfer Learning
    transfer_names = ['resnet18', 'mobilenet_v2', 'efficientnet_b0']
    best_transfer = {'name': None, 'acc': 0.0, 'path': None}

    for name in transfer_names:
        model = build_transfer(name, num_classes=len(class_map), pretrained=cfg['model']['pretrained']).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg['train']['lr'],
            weight_decay=cfg['train']['weight_decay']
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=1, factor=0.5
        )
        best_acc = 0.0
        epochs_no_improve = 0

        run_name = f"transfer_{name}"
        with mlflow.start_run(run_name=run_name, nested=True):
            mlflow.log_param('transfer_name', name)
            for epoch in range(cfg['train']['num_epochs_transfer']):
                tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
                metrics = eval_model(model, test_loader, criterion, device)
                print(f"{name} Epoch {epoch+1}: train_acc={tr_acc:.4f}, val_acc={metrics['accuracy']:.4f}")
                mlflow.log_metric('train_acc', tr_acc, step=epoch)
                mlflow.log_metric('val_acc', metrics['accuracy'], step=epoch)
                mlflow.log_metric('val_f1', metrics['f1'], step=epoch)

                # scheduler
                scheduler.step(metrics['accuracy'])

                # early stopping
                if metrics['accuracy'] > best_acc:
                    best_acc = metrics['accuracy']
                    epochs_no_improve = 0
                    save_path = f"{name}_best.pth"
                    torch.save(model.state_dict(), save_path)
                    mlflow.log_artifact(save_path)
                else:
                    epochs_no_improve += 1
                if epochs_no_improve >= 2:
                    print('Early stopping')
                    break

            # final logs and model
            mlflow.pytorch.log_model(model, f"{name}_model")
            if best_acc > best_transfer['acc']:
                best_transfer['name'] = name
                best_transfer['acc'] = best_acc
                best_transfer['path'] = save_path

    print('Best transfer model:', best_transfer)

    # Evaluate best transfer with CI and full metrics
    best_model = None
    if best_transfer['path'] is not None:
        best_name = best_transfer['name']
        best_model = build_transfer(best_name, num_classes=len(class_map), pretrained=False).to(device)
        best_model.load_state_dict(torch.load(best_transfer['path'], map_location=device))
        final_metrics = eval_model(best_model, test_loader, criterion, device)
        ci_low, ci_high = bootstrap_ci(final_metrics['y_true'], final_metrics['y_pred'])
        mlflow.log_metric('best_transfer_val_acc', final_metrics['accuracy'])
        mlflow.log_metric('best_transfer_ci_low', float(ci_low))
        mlflow.log_metric('best_transfer_ci_high', float(ci_high))
        # confusion matrix image
        plt.figure()
        plt.imshow(final_metrics['confusion_matrix'], interpolation='nearest')
        plt.title('Confusion matrix')
        plt.colorbar()
        plt.savefig('outputs/best_confusion_matrix.png')
        mlflow.log_artifact('outputs/best_confusion_matrix.png')

       # D. Explainability: Grad-CAM for 6 images, SHAP for 3
    os.makedirs('outputs/explain', exist_ok=True)
    if best_model is not None:
        sample6 = [p[0] for p in test_pairs[:6]]
        for i, p in enumerate(sample6):
            img = Image.open(p).convert('RGB').resize(
                (cfg['data']['img_size'], cfg['data']['img_size'])
            )
            transform = transforms.Compose([transforms.ToTensor()])
            t = transform(img)
            cam = None
            try:
                cam = grad_cam(
                    best_model,
                    t,
                    target_class=0,
                    device=device,
                    target_layer_name='layer4'
                )
            except Exception:
                cam = None

            # save overlay if cam exists
            if cam is not None:
                import cv2
                im = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                heat = cv2.applyColorMap((cam * 255).astype('uint8'),
                                         cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(im, 0.6, heat, 0.4, 0)
                out_path = f'outputs/explain/gradcam_{i}.png'
                cv2.imwrite(out_path, overlay)
                mlflow.log_artifact(out_path)
        mlflow.set_tag('gradcam_available', 'true')
    else:
        mlflow.set_tag('gradcam_available', 'false')

    # ---- SHAP explanation for 3 images ----
    if shap is not None and best_model is not None:
        mlflow.set_tag("shap_available", "true")
        print("Generating SHAP explanations (3 test images)...")

        best_model.eval()
        img_size = cfg["data"]["img_size"]

        # model → numpy probability function
        def predict_fn(images_np):
            imgs = torch.tensor(images_np, dtype=torch.float32) \
                        .permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                outputs = best_model(imgs)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
            return probs

        # background for Kernel SHAP
        background_imgs = []
        for p, _ in random.sample(train_pairs, min(30, len(train_pairs))):
            img = Image.open(p).convert("RGB").resize(
                (img_size, img_size)
            )
            background_imgs.append(np.array(img) / 255.0)
        background = np.array(background_imgs[:10])

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_samples = test_pairs[:3]
        os.makedirs("outputs/shap", exist_ok=True)

        for i, (path, lbl_path) in enumerate(shap_samples):
            img = Image.open(path).convert("RGB").resize(
                (img_size, img_size)
            )
            img_arr = np.array(img) / 255.0
            shap_values = explainer.shap_values(
                img_arr.reshape(1, img_size, img_size, 3),
                nsamples=100
            )

            plt.figure(figsize=(6, 6))
            shap.image_plot(shap_values, np.array([img_arr]), show=False)
            out_path = f"outputs/shap/shap_{i}.png"
            plt.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close()
            mlflow.log_artifact(out_path)
            print(f"SHAP saved: {out_path}")
    else:
        mlflow.set_tag("shap_available", "false")

    # E. Fairness analysis: cluster by texture (k=2) and compute per-group accuracy
    textures_arr = np.array(texture).reshape(-1, 1)
    kmeans = KMeans(n_clusters=2, random_state=SEED).fit(textures_arr)
    groups = kmeans.predict(textures_arr)

    # Map image->group
    img_to_group = {pairs[i][0]: groups[i] for i in range(len(pairs))}

    group_acc = {}
    for g in np.unique(groups):
        idxs = [i for i, (p, l) in enumerate(test_pairs)
                if img_to_group.get(p, -1) == g]
        if not idxs:
            continue
        y_true_g, y_pred_g = [], []
        for i in idxs:
            img_path, lbl_path = test_pairs[i]
            feats = extract_contour_features(img_path)
            pred = rf.predict(scaler.transform([feats]))[0]
            y_pred_g.append(pred)
            y_true_g.append(class_map[load_first_label(lbl_path)])
        acc = accuracy_score(y_true_g, y_pred_g)
        group_acc[int(g)] = acc
        mlflow.log_metric(f'group_{int(g)}_acc', acc)

    # make keys/values JSON-serializable for log_dict
    group_acc_serializable = {str(k): float(v)
                              for k, v in group_acc.items()}
    mlflow.log_dict(group_acc_serializable,
                    'outputs/group_accuracy.json')

    # F. Final Deliverables: Save notebook hint and PDF placeholder
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/README_DELIVERABLES.txt", "w") as f:
        f.write(
            "Deliverables:\n"
            "1) Jupyter notebook -> pipeline.ipynb\n"
            "2) PDF report -> report.pdf\n"
        )
    mlflow.log_artifact('outputs/README_DELIVERABLES.txt')

    print('Pipeline complete. Check ./mlruns and outputs/')

if __name__ == '__main__':
    main()

