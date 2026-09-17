import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# Use CPU and limit threads to avoid Jupyter kernel crash
torch.set_num_threads(2)

# -------------------------------------------------
# 1. English-Tamil Parallel Dataset
# -------------------------------------------------

data = [
    ("how are you", "நீங்கள் எப்படி இருக்கிறீர்கள்"),
    ("good morning", "காலை வணக்கம்"),
    ("thank you", "நன்றி"),
    ("what is your name", "உங்கள் பெயர் என்ன"),
    ("i am fine", "நான் நன்றாக இருக்கிறேன்"),
    ("where are you going", "நீங்கள் எங்கே செல்கிறீர்கள்"),
    ("good evening", "மாலை வணக்கம்"),
    ("i am a student", "நான் ஒரு மாணவர்"),
    ("i like tamil", "எனக்கு தமிழ் பிடிக்கும்"),
    ("see you tomorrow", "நாளை சந்திப்போம்")
]

# -------------------------------------------------
# 2. Create Vocabulary
# -------------------------------------------------

eng_vocab = {
    "<PAD>": 0,
    "<START>": 1,
    "<END>": 2,
    "<UNK>": 3
}

tam_vocab = {
    "<PAD>": 0,
    "<START>": 1,
    "<END>": 2,
    "<UNK>": 3
}

for eng, tam in data:

    for word in eng.lower().split():
        if word not in eng_vocab:
            eng_vocab[word] = len(eng_vocab)

    for word in tam.split():
        if word not in tam_vocab:
            tam_vocab[word] = len(tam_vocab)

tam_reverse = {
    value: key for key, value in tam_vocab.items()
}

# -------------------------------------------------
# 3. Convert Sentence to Numbers
# -------------------------------------------------

def encode(sentence, vocab):

    words = sentence.lower().split()

    ids = [vocab["<START>"]]

    for word in words:
        ids.append(vocab.get(word, vocab["<UNK>"]))

    ids.append(vocab["<END>"])

    return ids

# -------------------------------------------------
# 4. Attention-Based Encoder-Decoder
# -------------------------------------------------

class Translator(nn.Module):

    def __init__(self, input_size, output_size):

        super().__init__()

        self.embedding = nn.Embedding(
            input_size, 32
        )

        self.encoder = nn.GRU(
            32, 32, batch_first=True
        )

        self.decoder = nn.GRU(
            32, 32, batch_first=True
        )

        self.fc = nn.Linear(
            32, output_size
        )

    def forward(self, source, target):

        # Encoder
        source_embedding = self.embedding(source)

        encoder_output, hidden = self.encoder(
            source_embedding
        )

        # Decoder
        target_embedding = self.embedding(target)

        decoder_output, _ = self.decoder(
            target_embedding,
            hidden
        )

        # Generate output
        output = self.fc(decoder_output)

        # Attention
        attention_scores = torch.bmm(
            decoder_output,
            encoder_output.transpose(1, 2)
        )

        attention = torch.softmax(
            attention_scores,
            dim=2
        )

        return output, attention

# -------------------------------------------------
# 5. Create Model
# -------------------------------------------------

model = Translator(
    len(eng_vocab),
    len(tam_vocab)
)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# -------------------------------------------------
# 6. Train Model
# -------------------------------------------------

print("Training started...")

for epoch in range(100):

    total_loss = 0

    for english, tamil in data:

        source = torch.tensor(
            [encode(english, eng_vocab)],
            dtype=torch.long
        )

        target = torch.tensor(
            [encode(tamil, tam_vocab)],
            dtype=torch.long
        )

        optimizer.zero_grad()

        output, attention = model(
            source,
            target[:, :-1]
        )

        loss = criterion(
            output.reshape(
                -1,
                len(tam_vocab)
            ),
            target[:, 1:].reshape(-1)
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 20 == 0:

        print(
            "Epoch:",
            epoch + 1,
            "Loss:",
            round(total_loss, 2)
        )

# -------------------------------------------------
# 7. Translation Function
# -------------------------------------------------

def translate(sentence):

    model.eval()

    source = torch.tensor(
        [encode(sentence, eng_vocab)],
        dtype=torch.long
    )

    target = torch.tensor(
        [[tam_vocab["<START>"]]],
        dtype=torch.long
    )

    translated_words = []
    attention_values = []

    with torch.no_grad():

        for _ in range(10):

            output, attention = model(
                source,
                target
            )

            next_word = output[
                :, -1, :
            ].argmax(1)

            word_id = next_word.item()

            attention_values.append(
                attention[0, -1].numpy()
            )

            if word_id == tam_vocab["<END>"]:
                break

            translated_words.append(
                tam_reverse.get(
                    word_id,
                    "<UNK>"
                )
            )

            target = torch.cat(
                [
                    target,
                    next_word.unsqueeze(1)
                ],
                dim=1
            )

    return (
        " ".join(translated_words),
        attention_values
    )

# -------------------------------------------------
# 8. Test the Translator
# -------------------------------------------------

input_sentence = "how are you"

translation, attention = translate(
    input_sentence
)

print("\n-----------------------------")
print("English :", input_sentence)
print("Tamil   :", translation)
print("-----------------------------")

# -------------------------------------------------
# 9. Attention Visualization
# -------------------------------------------------

english_words = input_sentence.split()

if len(attention) > 0:

    attention_matrix = torch.tensor(
        attention
    )

    average_attention = attention_matrix.mean(
        dim=0
    ).numpy()

    average_attention = average_attention[
        :len(english_words)
    ]

    plt.figure(figsize=(7, 4))

    plt.bar(
        english_words,
        average_attention
    )

    plt.xlabel("English Source Words")
    plt.ylabel("Attention Weight")
    plt.title("Attention over Source Words")

    plt.show()

print("\nAttention visualization completed.")
