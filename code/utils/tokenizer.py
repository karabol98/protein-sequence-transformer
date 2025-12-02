# utils/tokenizer.py

# Tokenizer για πρωτεϊνικές αλληλουχίες
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
token2idx = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}  # +1 για padding στο 0
token2idx["X"] = 0  # padding/unknown

MAX_LEN = 150

def tokenize_sequence(seq):
    """
    Μετατρέπει μία πρωτεϊνική αλληλουχία σε αριθμητικό διάνυσμα σταθερού μήκους (με padding).
    """
    return [token2idx.get(aa, 0) for aa in seq[:MAX_LEN]] + [0] * (MAX_LEN - len(seq[:MAX_LEN]))
