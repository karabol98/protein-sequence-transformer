# utils/dataset.py
import torch
from torch.utils.data import Dataset
from utils.tokenizer import tokenize_sequence

class ProteinDataset(Dataset):
    def __init__(self, dataframe):
        self.sequences = dataframe["sequence"].tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        tokenized = tokenize_sequence(seq)
        return torch.tensor(tokenized, dtype=torch.long), torch.tensor(label, dtype=torch.long)
