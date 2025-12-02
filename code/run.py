# run.py

import os

print(" Βήμα 1: Εκπαίδευση μοντέλου...")
os.system("python train.py")

print("\ Βήμα 2: Αξιολόγηση στο validation set...")
os.system("python evaluate.py")

print("\n Βήμα 3: Αξιολόγηση στο test set...")
os.system("python test_model.py")

print("\n Βήμα 4: Σχεδίαση γραφημάτων...")
os.system("python plot_metrics.py")

print("\n Η εκτέλεση ολοκληρώθηκε.")
