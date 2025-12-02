# test_model.py

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from utils.dataset import ProteinDataset
from models.transformer import ProteinTransformer
from config import BATCH_SIZE, EMBED_DIM, NUM_CLASSES, BEST_MODEL_PATH

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test set
test_df = pd.read_csv("data/test_set.csv")
test_dataset = ProteinDataset(test_df)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# Load model
model = ProteinTransformer(vocab_size=21, embed_dim=EMBED_DIM, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Predict
true, preds = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        predicted = outputs.argmax(dim=1).cpu().tolist()
        preds += predicted
        true += labels.tolist()

# Results
print("\n--- Test Set Evaluation ---")
print(classification_report(true, preds, target_names=["Class A", "Class B", "Class C"]))

# Confusion Matrix
cm = confusion_matrix(true, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=["A", "B", "C"], yticklabels=["A", "B", "C"])
plt.title("Test Set Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("outputs/test_confusion_matrix.png")
plt.show()
