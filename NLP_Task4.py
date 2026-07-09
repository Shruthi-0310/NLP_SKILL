from collections import defaultdict, Counter

# ----------------------------------------
# 5-Gram Language Model with Kneser-Ney
# ----------------------------------------

class FiveGramKN:

    def __init__(self, discount=0.75):
        self.discount = discount

        # Sparse n-gram counts
        self.ngram_counts = [defaultdict(int) for _ in range(6)]
        self.context_counts = [defaultdict(int) for _ in range(6)]

        # Continuation statistics
        self.continuation = defaultdict(set)
        self.vocab = set()

    # ----------------------------------------
    # Tokenization
    # ----------------------------------------

    def tokenize(self, text):
        return text.lower().split()

    # ----------------------------------------
    # Training
    # ----------------------------------------

    def train(self, corpus):

        for sentence in corpus:

            words = ["<s>"] * 4 + self.tokenize(sentence) + ["</s>"]

            for word in words:
                self.vocab.add(word)

            length = len(words)

            for n in range(1, 6):

                for i in range(length - n + 1):

                    gram = tuple(words[i:i+n])

                    self.ngram_counts[n][gram] += 1

                    if n > 1:

                        context = gram[:-1]

                        self.context_counts[n][context] += 1

                        self.continuation[gram[-1]].add(context)

    # ----------------------------------------
    # OOV Handling
    # ----------------------------------------

    def replace_oov(self, words):

        return [w if w in self.vocab else "<UNK>" for w in words]

    # ----------------------------------------
    # Continuation Probability
    # ----------------------------------------

    def continuation_probability(self, word):

        if word not in self.continuation:
            return 1 / max(len(self.vocab), 1)

        total = sum(len(v) for v in self.continuation.values())

        return len(self.continuation[word]) / total

    # ----------------------------------------
    # Recursive Kneser-Ney
    # ----------------------------------------

    def kn_probability(self, ngram):

        n = len(ngram)

        if n == 1:

            return self.continuation_probability(ngram[0])

        context = ngram[:-1]

        count_ngram = self.ngram_counts[n].get(ngram, 0)

        count_context = self.context_counts[n].get(context, 0)

        if count_context == 0:

            return self.kn_probability(ngram[1:])

        discounted = max(count_ngram - self.discount, 0) / count_context

        unique_follow = 0

        for gram in self.ngram_counts[n]:

            if gram[:-1] == context:
                unique_follow += 1

        lambda_weight = (self.discount * unique_follow) / count_context

        lower = self.kn_probability(ngram[1:])

        return discounted + lambda_weight * lower

    # ----------------------------------------
    # Predict Next Word
    # ----------------------------------------

    def predict(self, query, top_k=5):

        words = ["<s>"] * 4 + self.tokenize(query)

        words = self.replace_oov(words)

        context = tuple(words[-4:])

        scores = []

        for word in self.vocab:

            if word in ["<s>"]:
                continue

            gram = context + (word,)

            prob = self.kn_probability(gram)

            scores.append((word, prob))

        scores.sort(key=lambda x: x[1], reverse=True)

        return scores[:top_k]


# ----------------------------------------
# Example Training Data
# ----------------------------------------

corpus = [

    "best places to visit in india",

    "best places to visit in chennai",

    "best places to visit near me",

    "best places to visit during summer",

    "best restaurants in chennai",

    "best tourist places in india",

    "places to visit in summer",

    "visit chennai during holidays",

    "best places to visit in kerala",

    "best places to visit in delhi"

]

# ----------------------------------------
# Train Model
# ----------------------------------------

model = FiveGramKN()

model.train(corpus)

# ----------------------------------------
# Prediction
# ----------------------------------------

query = "best places to visit"

print("\nUser Query:", query)

print("\nSuggestions:\n")

for word, prob in model.predict(query):

    print(word, "->", round(prob, 5))
