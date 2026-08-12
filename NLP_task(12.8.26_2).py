# ============================================
# NLP Skill Task
# Search Query Spelling Corrector
# ============================================

import re

# 1. Load the spelling-error corpus
file_path = "missp.dat"

correct_words = set()

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()

        # Correct words start with $
        if line.startswith("$"):
            word = line[1:].strip().lower()

            if word:
                correct_words.add(word)

print("Vocabulary size:", len(correct_words))


# ============================================
# 2. Edit Distance
# ============================================

def edit_distance(word1, word2):

    m = len(word1)
    n = len(word2)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):

            if word1[i - 1] == word2[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]


# ============================================
# 3. Find closest matching word
# ============================================

def correct_word(word):

    if word in correct_words:
        return word

    best_word = word
    best_distance = float("inf")

    for candidate in correct_words:

        # Avoid unnecessary comparisons
        if abs(len(word) - len(candidate)) > best_distance:
            continue

        distance = edit_distance(word, candidate)

        if distance < best_distance:
            best_distance = distance
            best_word = candidate

    return best_word


# ============================================
# 4. Correct the search query
# ============================================

def correct_query(query):

    # Tokenize query
    words = query.lower().split()

    corrected_words = []
    incorrect_words = []
    suggestions = {}

    for word in words:

        # Remove punctuation
        clean_word = re.sub(r'[^a-z]', '', word)

        # Check vocabulary
        if clean_word in correct_words:
            corrected_words.append(clean_word)

        else:
            suggestion = correct_word(clean_word)

            incorrect_words.append(clean_word)
            suggestions[clean_word] = suggestion
            corrected_words.append(suggestion)

    corrected_query = " ".join(corrected_words)

    return incorrect_words, suggestions, corrected_query


# ============================================
# 5. User Input
# ============================================

query = input("\nEnter your search query: ")


# ============================================
# 6. Correct Query
# ============================================

incorrect, suggestions, corrected = correct_query(query)


# ============================================
# 7. Display Results
# ============================================

print("\n===================================")

print("Original Query:")
print(query)

print("\nIncorrect Words:")

if incorrect:
    print(incorrect)
else:
    print("No spelling errors found.")


print("\nSuggested Corrections:")

if suggestions:
    for wrong, right in suggestions.items():
        print(wrong, "->", right)
else:
    print("No corrections needed.")


print("\nCorrected Query:")
print(corrected)

print("===================================")
