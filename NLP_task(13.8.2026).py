import re
from collections import Counter

# ============================================================
# SMART NEXT-WORD PREDICTOR
# ============================================================

# 1. LOAD DATASET
# ------------------------------------------------------------

with open("train.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset loaded successfully!")
print("Total characters:", len(text))


# 2. CLEAN AND TOKENIZE
# ------------------------------------------------------------

text = text.lower()

# Extract only words
words = re.findall(r"\b[a-z]+\b", text)

print("Total words:", len(words))
print("First 20 words:", words[:20])


# 3. BUILD UNIGRAM, BIGRAM AND TRIGRAM TABLES
# ------------------------------------------------------------

# Unigram = one word
unigram = Counter(words)

# Bigram = two consecutive words
bigram = Counter(zip(words, words[1:]))

# Trigram = three consecutive words
trigram = Counter(zip(words, words[1:], words[2:]))

print("\nN-gram tables created!")
print("Unique unigrams:", len(unigram))
print("Unique bigrams:", len(bigram))
print("Unique trigrams:", len(trigram))


# 4. CALCULATE PROBABILITIES
# ------------------------------------------------------------

# Unigram probability
total_words = len(words)

unigram_prob = {}

for word, count in unigram.items():
    unigram_prob[word] = count / total_words


# Bigram probability
# P(word2 | word1) = count(word1,word2) / count(word1)

bigram_prob = {}

for pair, count in bigram.items():
    word1 = pair[0]
    bigram_prob[pair] = count / unigram[word1]


# Trigram probability
# P(word3 | word1,word2)
# = count(word1,word2,word3) / count(word1,word2)

trigram_prob = {}

for tri, count in trigram.items():
    first_two = (tri[0], tri[1])
    trigram_prob[tri] = count / bigram[first_two]


print("\nProbabilities calculated successfully!")


# 5. NEXT-WORD PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_next(sentence, top_n=5):

    # Clean user input
    input_words = re.findall(
        r"\b[a-z]+\b",
        sentence.lower()
    )

    if len(input_words) == 0:
        return []


    candidates = {}


    # --------------------------------------------------------
    # TRIGRAM PREDICTION
    # --------------------------------------------------------

    if len(input_words) >= 2:

        word1 = input_words[-2]
        word2 = input_words[-1]

        for (a, b, c), probability in trigram_prob.items():

            if a == word1 and b == word2:

                candidates[c] = probability


    # --------------------------------------------------------
    # BIGRAM PREDICTION
    # --------------------------------------------------------

    if len(candidates) == 0:

        last_word = input_words[-1]

        for (a, b), probability in bigram_prob.items():

            if a == last_word:

                candidates[b] = probability


    # --------------------------------------------------------
    # UNIGRAM PREDICTION
    # --------------------------------------------------------

    # If neither bigram nor trigram is found,
    # use the most frequent words.

    if len(candidates) == 0:

        candidates = unigram_prob


    # --------------------------------------------------------
    # SORT BY PROBABILITY
    # --------------------------------------------------------

    predictions = sorted(
        candidates.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return predictions[:top_n]


# 6. USER INPUT
# ------------------------------------------------------------

print("\n")
print("=" * 50)
print("       SMART NEXT-WORD PREDICTOR")
print("=" * 50)

while True:

    sentence = input(
        "\nEnter a sentence "
        "(type 'exit' to stop): "
    )

    # Stop program
    if sentence.lower().strip() == "exit":
        print("\nProgram stopped.")
        break


    # Get predictions
    predictions = predict_next(sentence, 5)


    # Display predictions
    print("\nTop predicted next words:")


    if len(predictions) > 0:

        for i, (word, probability) in enumerate(
            predictions,
            start=1
        ):

            print(
                f"{i}. {word} - "
                f"{probability:.4f}"
            )

    else:

        print("No prediction found.")
