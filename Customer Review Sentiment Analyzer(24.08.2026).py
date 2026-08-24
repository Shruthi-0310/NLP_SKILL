# ============================================================
# NLP SKILL TASK
# LSTM CUSTOMER REVIEW SENTIMENT ANALYZER
# ============================================================

# If packages are not installed, uncomment the next line
# !pip install pandas numpy scikit-learn torch matplotlib


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import re
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader


# ============================================================
# 2. SET RANDOM SEED
# ============================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ============================================================
# 3. CHECK DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("PyTorch Version:", torch.__version__)
print("Using Device:", device)


# ============================================================
# 4. LOAD IMDb 50K DATASET
# ============================================================

FILE_PATH = "IMDB Dataset.csv"

try:

    df = pd.read_csv(FILE_PATH)

except FileNotFoundError:

    print("\nERROR: IMDB Dataset.csv was not found.")
    print("Place 'IMDB Dataset.csv' in the same folder as")
    print("your Jupyter Notebook.")
    raise


print("\nDataset loaded successfully!")

print("Dataset Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())


# ============================================================
# 5. CONVERT SENTIMENT TO NUMBERS
# ============================================================

# Negative = 0
# Positive = 1

df["label"] = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

print("\nLabel Distribution:")
print(df["label"].value_counts())


# ============================================================
# 6. CLEAN TEXT
# ============================================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(
        r"<.*?>",
        " ",
        text
    )

    # Keep only alphabets and spaces
    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


df["clean_review"] = df["review"].apply(clean_text)


print("\nOriginal Review:")
print(df["review"].iloc[0])

print("\nCleaned Review:")
print(df["clean_review"].iloc[0])


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

train_reviews, test_reviews, train_labels, test_labels = train_test_split(
    df["clean_review"].values,
    df["label"].values,
    test_size=0.20,
    random_state=42,
    stratify=df["label"].values
)

print("\nTraining Samples:", len(train_reviews))
print("Testing Samples:", len(test_reviews))


# ============================================================
# 8. TOKENIZATION
# ============================================================

def tokenize(text):

    return text.split()


sample_text = "The movie was excellent and enjoyable."

print("\nTokenization Example:")
print(tokenize(sample_text))


# ============================================================
# 9. CREATE VOCABULARY
# ============================================================

MAX_VOCAB_SIZE = 20000

counter = Counter()

for review in train_reviews:

    counter.update(
        tokenize(review)
    )


most_common_words = counter.most_common(
    MAX_VOCAB_SIZE - 2
)


# Special tokens
vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}


for word, count in most_common_words:

    vocab[word] = len(vocab)


print("\nVocabulary Size:", len(vocab))

print("\nFirst 20 Vocabulary Words:")

for word, index in list(vocab.items())[:20]:

    print(
        word,
        "->",
        index
    )


# ============================================================
# 10. CONVERT TEXT TO INTEGER SEQUENCE
# ============================================================

def text_to_sequence(text):

    tokens = tokenize(text)

    sequence = []

    for word in tokens:

        if word in vocab:

            sequence.append(
                vocab[word]
            )

        else:

            sequence.append(
                vocab["<UNK>"]
            )

    return sequence


sample_sequence = text_to_sequence(
    "the movie was excellent"
)

print("\nInteger Sequence Example:")
print(sample_sequence)


# ============================================================
# 11. PAD SEQUENCES
# ============================================================

MAX_LENGTH = 200


def pad_sequence(
    sequence,
    max_length=MAX_LENGTH
):

    # Truncate long sequences
    if len(sequence) > max_length:

        sequence = sequence[:max_length]

    # Pad short sequences
    else:

        sequence = sequence + [
            0
        ] * (
            max_length - len(sequence)
        )

    return sequence


padded_sample = pad_sequence(
    sample_sequence
)

print("\nOriginal Sequence Length:",
      len(sample_sequence))

print(
    "Padded Sequence Length:",
    len(padded_sample)
)


# ============================================================
# 12. CREATE VALIDATION DATA
# ============================================================

train_reviews_final, val_reviews, train_labels_final, val_labels = train_test_split(
    train_reviews,
    train_labels,
    test_size=0.10,
    random_state=42,
    stratify=train_labels
)


print("\nFinal Dataset Split:")
print("----------------------------")
print("Training   :", len(train_reviews_final))
print("Validation :", len(val_reviews))
print("Testing    :", len(test_reviews))


# ============================================================
# 13. PYTORCH DATASET
# ============================================================

class IMDBDataset(Dataset):

    def __init__(
        self,
        reviews,
        labels
    ):

        self.reviews = reviews
        self.labels = labels

    def __len__(self):

        return len(self.reviews)

    def __getitem__(self, index):

        # Convert review to sequence
        sequence = text_to_sequence(
            self.reviews[index]
        )

        # Pad sequence
        sequence = pad_sequence(
            sequence
        )

        # Convert to tensor
        sequence = torch.tensor(
            sequence,
            dtype=torch.long
        )

        # Convert label to tensor
        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return sequence, label


# ============================================================
# 14. CREATE DATASETS
# ============================================================

train_dataset = IMDBDataset(
    train_reviews_final,
    train_labels_final
)

val_dataset = IMDBDataset(
    val_reviews,
    val_labels
)

test_dataset = IMDBDataset(
    test_reviews,
    test_labels
)


# ============================================================
# 15. CREATE DATALOADERS
# ============================================================

BATCH_SIZE = 64

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("\nDataLoaders created successfully!")


# ============================================================
# 16. BUILD LSTM MODEL
# ============================================================

class LSTMSentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3
    ):

        super().__init__()

        # Embedding Layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Fully Connected Layer
        self.fc = nn.Linear(
            hidden_dim,
            1
        )

        # Dropout
        self.dropout = nn.Dropout(
            dropout
        )


    def forward(self, x):

        # Embedding
        embedded = self.embedding(x)

        # LSTM
        output, (hidden, cell) = self.lstm(
            embedded
        )

        # Take final hidden state
        hidden = hidden[-1]

        # Dropout
        hidden = self.dropout(
            hidden
        )

        # Fully Connected
        output = self.fc(
            hidden
        )

        return output.squeeze(1)


# ============================================================
# 17. CREATE MODEL
# ============================================================

model = LSTMSentimentModel(
    vocab_size=len(vocab),
    embedding_dim=128,
    hidden_dim=128,
    num_layers=2,
    dropout=0.3
)

model = model.to(device)


print("\nModel:")
print(model)


# ============================================================
# 18. LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


print("\nLoss Function:")
print(criterion)

print("\nOptimizer:")
print(optimizer)


# ============================================================
# 19. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader
):

    model.train()

    total_loss = 0

    for sequences, labels in loader:

        sequences = sequences.to(device)

        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(
            sequences
        )

        # Calculate loss
        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()


    return total_loss / len(loader)


# ============================================================
# 20. VALIDATION FUNCTION
# ============================================================

def validate(
    model,
    loader
):

    model.eval()

    total_loss = 0

    with torch.no_grad():

        for sequences, labels in loader:

            sequences = sequences.to(device)

            labels = labels.to(device)

            outputs = model(
                sequences
            )

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()


    return total_loss / len(loader)


# ============================================================
# 21. TRAIN MODEL
# ============================================================

EPOCHS = 5

train_losses = []
val_losses = []


print("\n")
print("=" * 60)
print("TRAINING LSTM MODEL")
print("=" * 60)


for epoch in range(EPOCHS):

    train_loss = train_one_epoch(
        model,
        train_loader
    )

    val_loss = validate(
        model,
        val_loader
    )

    train_losses.append(
        train_loss
    )

    val_losses.append(
        val_loss
    )

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Training Loss   : {train_loss:.4f}"
    )

    print(
        f"Validation Loss : {val_loss:.4f}"
    )


# ============================================================
# 22. PLOT TRAINING / VALIDATION LOSS
# ============================================================

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    marker="o",
    label="Training Loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    val_losses,
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title(
    "Training and Validation Loss"
)

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# 23. EVALUATE MODEL ON TEST DATA
# ============================================================

model.eval()

all_predictions = []
all_actual = []


with torch.no_grad():

    for sequences, labels in test_loader:

        sequences = sequences.to(device)

        outputs = model(
            sequences
        )

        # Convert logits to probabilities
        probabilities = torch.sigmoid(
            outputs
        )

        # Positive if probability >= 0.5
        predictions = (
            probabilities >= 0.5
        ).int()

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_actual.extend(
            labels.numpy()
        )


# ============================================================
# 24. CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    all_actual,
    all_predictions
)

precision = precision_score(
    all_actual,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_actual,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_actual,
    all_predictions,
    zero_division=0
)


print("\n")
print("=" * 60)
print("FINAL MODEL EVALUATION")
print("=" * 60)

print(
    f"Accuracy  : {accuracy * 100:.2f}%"
)

print(
    f"Precision : {precision * 100:.2f}%"
)

print(
    f"Recall    : {recall * 100:.2f}%"
)

print(
    f"F1-Score  : {f1 * 100:.2f}%"
)


# ============================================================
# 25. CLASSIFICATION REPORT
# ============================================================

print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_actual,
        all_predictions,
        target_names=[
            "Negative",
            "Positive"
        ],
        zero_division=0
    )
)


# ============================================================
# 26. PREDICTION FUNCTION
# ============================================================

def predict_sentiment(review):

    model.eval()

    # Clean review
    cleaned_review = clean_text(
        review
    )

    # Convert to sequence
    sequence = text_to_sequence(
        cleaned_review
    )

    # Pad sequence
    sequence = pad_sequence(
        sequence
    )

    # Convert to tensor
    sequence = torch.tensor(
        sequence,
        dtype=torch.long
    )

    # Add batch dimension
    sequence = sequence.unsqueeze(0)

    # Move to device
    sequence = sequence.to(device)


    with torch.no_grad():

        # Model prediction
        output = model(
            sequence
        )

        # Convert to probability
        probability = torch.sigmoid(
            output
        ).item()


    # Determine sentiment
    if probability >= 0.5:

        sentiment = "Positive"

        confidence = probability

    else:

        sentiment = "Negative"

        confidence = 1 - probability


    print("\n")
    print("=" * 50)
    print("SENTIMENT ANALYSIS")
    print("=" * 50)

    print(
        "Review:",
        review
    )

    print(
        "\nPredicted Sentiment:",
        sentiment
    )

    print(
        f"Confidence: {confidence * 100:.2f}%"
    )

    print("=" * 50)


    return sentiment, confidence


# ============================================================
# 27. REQUIRED SAMPLE INPUT
# ============================================================

review = (
    "The movie was excellent and very enjoyable."
)

predict_sentiment(
    review
)


# ============================================================
# 28. TEST MORE REVIEWS
# ============================================================

predict_sentiment(
    "This movie was amazing and I really enjoyed it."
)

predict_sentiment(
    "The movie was boring and disappointing."
)

predict_sentiment(
    "I hated this movie. It was a complete waste of time."
)


# ============================================================
# 29. SAVE TRAINED MODEL
# ============================================================

torch.save(
    model.state_dict(),
    "imdb_lstm_model.pth"
)

print(
    "\nModel saved as: imdb_lstm_model.pth"
)


# ============================================================
# 30. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("PROJECT COMPLETED")
print("=" * 60)

print("Dataset       : IMDb 50K")
print("Model         : PyTorch LSTM")
print("Vocabulary    :", len(vocab))
print("Max Sequence  :", MAX_LENGTH)
print("Epochs        :", EPOCHS)

print(
    f"Accuracy      : {accuracy * 100:.2f}%"
)

print(
    f"Precision     : {precision * 100:.2f}%"
)

print(
    f"Recall        : {recall * 100:.2f}%"
)

print(
    f"F1-Score      : {f1 * 100:.2f}%"
)

print("=" * 60)
