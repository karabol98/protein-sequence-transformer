# 🧬 Protein Sequence Classification with Transformers

A Deep Learning project applied to Bioinformatics, designed to classify protein sequences using a custom **Transformer architecture**. This project demonstrates the entire ML pipeline from data preprocessing and tokenization to model training and evaluation.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
![Bioinformatics](https://img.shields.io/badge/Domain-Bioinformatics-green)

## 📂 Project Structure

* **`models/`**: Contains the neural network architecture (`transformer.py`).
* **`utils/`**: Helper scripts for data handling (`dataset.py`) and sequence processing (`tokenizer.py`).
* **`train.py`**: Main script to train the model.
* **`evaluate.py`**: Script to test model performance on unseen data.
* **`plot_metrics.py`**: Visualization tools for loss and accuracy curves.

## 🚀 Key Features

* **Custom Tokenizer:** Implements a k-mer or character-level tokenizer for biological sequences.
* **Transformer Model:** A custom implementation of the Transformer Encoder (Self-Attention mechanism) tailored for protein data.
* **Data Pipeline:** Efficient loading and batching of large CSV datasets.
* **Metrics:** Tracks Accuracy, Precision, Recall, and F1-score.

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/karabol98/protein-sequence-transformer.git](https://github.com/YOUR_USERNAME/Protein-Transformer-Project.git)
    cd Protein-Transformer-Project
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 📊 Data Setup

Due to the large size of the training dataset, it is hosted externally.

👉 **[Download Training Data (CSV)](https://drive.google.com/drive/folders/1JW2T753bUiGo3a8yeZ-09SktpSSV-AR3?usp=sharing)**

**Instructions:**
1. Download the `.csv` file from the link above.
2. Create a folder named `data/` in the project root.
3. Place the downloaded file inside the `data/` folder.
## ⚙️ Usage

### Training the Model
To start the training process with default hyperparameters:
```bash
python train.py