# ✅ updated train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from utils.dataset import ProteinDataset
from models.transformer import ProteinTransformer
from config import BATCH_SIZE, EPOCHS, LR, EMBED_DIM, NUM_CLASSES, PATIENCE, DATA_PATH, BEST_MODEL_PATH, LOG_FILE, N_SAMPLE_PREDICTIONS
import csv
import random
import os
import numpy as np
from torch.nn.utils import clip_grad_norm_

# ------------------- Seed -------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ------------------- Device -------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------- Load Data -------------------
df = pd.read_csv(DATA_PATH)
train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=42, stratify=df['label'])
train_df, val_df = train_test_split(train_val_df, test_size=0.1765, random_state=42, stratify=train_val_df['label'])
os.makedirs("data", exist_ok=True)
test_df.to_csv("data/test_set.csv", index=False)

train_dataset = ProteinDataset(train_df)
val_dataset = ProteinDataset(val_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# ------------------- Class Weights -------------------
labels = df['label']
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)

# ------------------- Model -------------------
model = ProteinTransformer(vocab_size=21, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES)
if os.path.exists(BEST_MODEL_PATH):
    try:
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
        print("\u2705 Προηγούμενο μοντέλο φορτώθηκε, συνεχίζουμε εκπαίδευση.")
    except RuntimeError as e:
        print("\u26a0\ufe0f Σφάλμα κατά τη φόρτωση μοντέλου — ξεκινάμε από την αρχή.\n", e)
else:
    print("\u26a0\ufe0f Δεν βρέθηκε προηγούμενο μοντέλο, ξεκινάμε από την αρχή.")
model.to(DEVICE)

# ------------------- Loss, Optimizer, Scheduler -------------------
criterion = nn.CrossEntropyLoss(weight=weights_tensor)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)

best_acc = 0
patience_counter = 0

# ------------------- Logging -------------------
with open(LOG_FILE, mode="w", newline="") as logfile:
    logwriter = csv.writer(logfile)
    logwriter.writerow(["epoch", "train_loss", "val_accuracy"])

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for batch in train_loader:
            inputs, labels = batch
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

        # Evaluation
        model.eval()
        preds, true = [], []
        with torch.no_grad():
            for batch in val_loader:
                inputs, labels = batch
                inputs = inputs.to(DEVICE)
                outputs = model(inputs)
                preds += outputs.argmax(dim=1).cpu().tolist()
                true += labels.tolist()

        acc = accuracy_score(true, preds)
        print(f"Validation Accuracy: {acc:.4f}")

        logwriter.writerow([epoch + 1, f"{avg_loss:.4f}", f"{acc:.4f}"])
        scheduler.step(acc)

        if acc > best_acc:
            best_acc = acc
            patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

if best_acc == 0:
    print("No improvement detected during training. Saving final model manually.")
    torch.save(model.state_dict(), BEST_MODEL_PATH)

# ------------------- Sample Predictions -------------------
model.eval()
sample_indices = random.sample(range(len(val_dataset)), N_SAMPLE_PREDICTIONS)
print("\nSample Predictions:")
with torch.no_grad():
    for idx in sample_indices:
        seq, label = val_dataset[idx]
        input_tensor = seq.unsqueeze(0).to(DEVICE)
        output = model(input_tensor)
        pred = output.argmax(dim=1).item()
        print(f"True Label: {label}, Predicted: {pred}")