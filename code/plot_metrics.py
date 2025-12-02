# plot_metrics.py

import pandas as pd
import matplotlib.pyplot as plt
from config import LOG_FILE

# Load training log
log_df = pd.read_csv(LOG_FILE)

# Convert to numeric if needed
log_df['train_loss'] = pd.to_numeric(log_df['train_loss'], errors='coerce')
log_df['val_accuracy'] = pd.to_numeric(log_df['val_accuracy'], errors='coerce')

# Plot loss
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(log_df['epoch'], log_df['train_loss'], marker='o')
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)

# Plot accuracy
plt.subplot(1, 2, 2)
plt.plot(log_df['epoch'], log_df['val_accuracy'], marker='o', color='green')
plt.title("Validation Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)

plt.tight_layout()
plt.savefig("outputs/training_metrics.png")
plt.show()
