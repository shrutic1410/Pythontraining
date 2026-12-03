
import re
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from gensim.downloader import load

# -----------------------------------------
# 1. CREATE A LABELLED DATASET (360 SAMPLES)
# -----------------------------------------

random.seed(42)

positive_templates = [
    "I absolutely love this product",
    "The service was excellent and wonderful",
    "I am very happy with the experience",
    "This is an amazing and fantastic experience",
    "The quality is great and impressive",
    "I really enjoyed this service",
    "The product works perfectly",
    "I am satisfied with the excellent result",
    "The experience was pleasant and delightful",
    "This is the best purchase I made",
    "The support team was helpful and friendly",
    "Everything was good and outstanding"
]

negative_templates = [
    "I absolutely hate this product",
    "The service was terrible and horrible",
    "I am very unhappy with the experience",
    "This is an awful and disappointing experience",
    "The quality is poor and disappointing",
    "I really disliked this service",
    "The product does not work properly",
    "I am dissatisfied with the bad result",
    "The experience was unpleasant and frustrating",
    "This is the worst purchase I made",
    "The support team was rude and unhelpful",
    "Everything was bad and unacceptable"
]

neutral_templates = [
    "The product is available in the store",
    "The service was provided yesterday",
    "I received the product today",
    "This is a regular customer experience",
    "The quality is as described",
    "I used this service last week",
    "The product has standard features",
    "The result was recorded in the report",
    "The experience was normal and ordinary",
    "This purchase was completed yesterday",
    "The support team answered my question",
    "The product is currently in stock"
]

# Create 120 samples for each class
data = []

for label, templates in [
    ("positive", positive_templates),
    ("negative", negative_templates),
    ("neutral", neutral_templates)
]:
    for i in range(120):
        sentence = templates[i % len(templates)]

        # Add small variations to the sentences
        if i % 3 == 0:
            sentence += " today"
        elif i % 3 == 1:
            sentence += " for me"

        data.append((sentence, label))

random.shuffle(data)

df = pd.DataFrame(data, columns=["text", "label"])

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())

# -----------------------------------------
# 2. TEXT CLEANING AND TOKENIZATION
# -----------------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

def tokenize(text):
    return text.split()

df["tokens"] = df["clean_text"].apply(tokenize)

print("\nCleaned text samples:")
print(df[["clean_text", "tokens"]].head())

# -----------------------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------------------

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------------
# 4. TF-IDF + LOGISTIC REGRESSION
# -----------------------------------------

tfidf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

tfidf_pipeline.fit(X_train, y_train)

tfidf_predictions = tfidf_pipeline.predict(X_test)

tfidf_accuracy = accuracy_score(
    y_test, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)

print("\n========== TF-IDF BASELINE ==========")
print("Accuracy:", round(tfidf_accuracy, 4))
print("Macro F1 Score:", round(tfidf_f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, tfidf_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, tfidf_predictions))

# -----------------------------------------
# 5. TOP 10 IMPORTANT WORDS PER CLASS
# -----------------------------------------

vectorizer = tfidf_pipeline.named_steps["tfidf"]
classifier = tfidf_pipeline.named_steps["classifier"]

feature_names = np.array(vectorizer.get_feature_names_out())

print("\n========== TOP 10 IMPORTANT WORDS ==========")

for i, class_name in enumerate(classifier.classes_):
    top_indices = np.argsort(classifier.coef_[i])[-10:][::-1]

    print(f"\nClass: {class_name}")

    for word in feature_names[top_indices]:
        print(word)

# -----------------------------------------
# 6. LOAD PRETRAINED GLOVE EMBEDDINGS
# -----------------------------------------

print("\nLoading GloVe embeddings...")

# Downloads the pretrained 50-dimensional GloVe model
glove_model = load("glove-wiki-gigaword-50")

print("GloVe model loaded successfully!")

# -----------------------------------------
# 7. FIND 5 NEAREST WORDS
# -----------------------------------------

selected_words = ["king", "computer"]

print("\n========== NEAREST WORDS ==========")

for word in selected_words:
    print(f"\n5 nearest words to '{word}':")

    if word in glove_model:
        print(glove_model.most_similar(word, topn=5))
    else:
        print("Word not found in vocabulary")

# -----------------------------------------
# 8. WORD ANALOGY
# king - man + woman = queen
# -----------------------------------------

print("\n========== WORD ANALOGY ==========")

analogy = glove_model.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print("king - man + woman =", analogy[0][0])
print("Similarity score:", round(analogy[0][1], 4))

# -----------------------------------------
# 9. CREATE SENTENCE VECTORS
# BY AVERAGING WORD VECTORS
# -----------------------------------------

def sentence_vector(sentence, model):
    words = sentence.split()

    vectors = [
        model[word]
        for word in words
        if word in model
    ]

    if len(vectors) == 0:
        return np.zeros(model.vector_size)

    return np.mean(vectors, axis=0)

X_train_vectors = np.array([
    sentence_vector(text, glove_model)
    for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text, glove_model)
    for text in X_test
])

print("\nSentence vector shape:", X_train_vectors.shape)

# -----------------------------------------
# 10. TRAIN LOGISTIC REGRESSION
# USING GLOVE SENTENCE VECTORS
# -----------------------------------------

glove_classifier = LogisticRegression(
    max_iter=1000,
    random_state=42
)

glove_classifier.fit(X_train_vectors, y_train)

glove_predictions = glove_classifier.predict(X_test_vectors)

glove_accuracy = accuracy_score(
    y_test, glove_predictions
)

glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)

print("\n========== GLOVE RESULTS ==========")
print("Accuracy:", round(glove_accuracy, 4))
print("Macro F1 Score:", round(glove_f1, 4))

print("\nGloVe Confusion Matrix:")
print(confusion_matrix(y_test, glove_predictions))

# -----------------------------------------
# 11. COMPARE TF-IDF AND GLOVE
# -----------------------------------------

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe + Logistic Regression"
    ],
    "Accuracy": [
        tfidf_accuracy,
        glove_accuracy
    ],
    "Macro F1": [
        tfidf_f1,
        glove_f1
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# -----------------------------------------
# 12. FINAL CONCLUSION
# -----------------------------------------

print("\n========== CONCLUSION ==========")

if tfidf_accuracy > glove_accuracy:
    print("TF-IDF achieved better accuracy.")
elif glove_accuracy > tfidf_accuracy:
    print("GloVe achieved better accuracy.")
else:
    print("Both models achieved equal accuracy.")

print("Task 3 completed successfully!")
