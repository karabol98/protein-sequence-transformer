# ✅ updated evaluate.py
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from utils.dataset import ProteinDataset
from models.transformer import ProteinTransformer
from config import BEST_MODEL_PATH, EMBED_DIM, NUM_CLASSES, BATCH_SIZE
import csv
from collections import Counter

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and split data
df = pd.read_csv("data/Training_Data.csv")
_, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
val_sequences = val_df["sequence"].tolist()
val_dataset = ProteinDataset(val_df)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

# Load model
model = ProteinTransformer(vocab_size=21, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Predict
true, preds, probs_list = [], [], []
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        predicted = outputs.argmax(dim=1).cpu().tolist()
        preds += predicted
        true += labels.tolist()
        probs = torch.softmax(outputs, dim=1).cpu().tolist()
        probs_list += [max(p) for p in probs]

# Classification Report
print(classification_report(true, preds, target_names=["Class A", "Class B", "Class C"]))

# Confusion Matrix
cm = confusion_matrix(true, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["A", "B", "C"], yticklabels=["A", "B", "C"])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Save predictions to CSV
with open("predictions.csv", mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["sequence", "true_label", "predicted_label", "confidence"])
    for seq, true_label, pred_label, confidence in zip(val_sequences, true, preds, probs_list):
        writer.writerow([seq, true_label, pred_label, f"{confidence:.4f}"])

print("\u2705 Προβλέψεις αποθηκεύτηκαν στο predictions.csv")
print("Prediction Distribution:", Counter(preds))
