import torch
import torch.nn as nn
from torch.utils.data import Dataset

# padding index=0
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
token2idx = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
token2idx["X"] = 0  # padding/unknown

MAX_LEN = 150

# Tokenizer
def tokenize_sequence(seq):
    return [token2idx.get(aa, 0) for aa in seq[:MAX_LEN]] + [0] * (MAX_LEN - len(seq[:MAX_LEN]))

# Dataset class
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

# Transformer model with Dropout and batch_first
class ProteinTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dropout=0.1,
            batch_first=True  # enables (batch, seq, embed) input without permute
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x)      # (batch, seq_len, embed_dim)
        x = self.encoder(x)        # (batch, seq_len, embed_dim)
        x = x.mean(dim=1)          # global average pooling
        return self.fc(x)

