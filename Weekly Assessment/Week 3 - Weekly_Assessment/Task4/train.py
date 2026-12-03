
# train.py

import time
import numpy as np
import pandas as pd
import torch

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset

dataset = load_dataset("rotten_tomatoes")

train_data = dataset["train"].shuffle(seed=42).select(range(3000))
val_data = dataset["validation"].shuffle(seed=42).select(range(1000))

X_train = train_data["text"]
y_train = train_data["label"]

X_val = val_data["text"]
y_val = val_data["label"]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# 2. DistilBERT tokenizer output

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "This movie is absolutely wonderful.",
    "The film was boring and disappointing."
]

tokens = tokenizer(
    sentences,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

print("\nTOKENIZER OUTPUT")
print("Tokens:", tokenizer.convert_ids_to_tokens(
    tokens["input_ids"][0]
))
print("Input IDs:", tokens["input_ids"])
print("Attention Mask:", tokens["attention_mask"])


# 3. Sentiment analysis pipeline

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model_name
)

test_sentences = [
    "This movie is amazing and entertaining.",
    "The story was terrible and boring.",
    "I really enjoyed watching this film."
]

print("\nSENTIMENT ANALYSIS")

for sentence in test_sentences:
    result = sentiment_pipeline(sentence)
    print(sentence)
    print(result)


# 4. TF-IDF baseline model

print("\nTRAINING TF-IDF MODEL")

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    stop_words="english"
)

start = time.time()

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train_tfidf, y_train)

tfidf_train_time = time.time() - start

start = time.time()

tfidf_predictions = lr_model.predict(X_val_tfidf)

tfidf_inference_time = (
    time.time() - start
) / len(X_val)

tfidf_accuracy = accuracy_score(
    y_val, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_val, tfidf_predictions,
    average="macro"
)


# 5. Prepare DistilBERT dataset

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )


tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)

train_tokenized = tokenized_dataset["train"].shuffle(
    seed=42
).select(range(3000))

val_tokenized = tokenized_dataset["validation"].shuffle(
    seed=42
).select(range(1000))

train_tokenized = train_tokenized.rename_column(
    "label", "labels"
)

val_tokenized = val_tokenized.rename_column(
    "label", "labels"
)

# Remove original text column
train_tokenized = train_tokenized.remove_columns(["text"])
val_tokenized = val_tokenized.remove_columns(["text"])


# 6. Load DistilBERT model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label={
        0: "NEGATIVE",
        1: "POSITIVE"
    },
    label2id={
        "NEGATIVE": 0,
        "POSITIVE": 1
    }
)


# 7. Evaluation metrics

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(
        labels, predictions
    )

    macro_f1 = f1_score(
        labels, predictions,
        average="macro"
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# 8. Training arguments

training_args = TrainingArguments(
    output_dir="./distilbert_results",

    num_train_epochs=2,

    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,

    learning_rate=2e-5,

    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",

    logging_steps=50,

    report_to="none",

    fp16=torch.cuda.is_available()
)


# 9. Fine-tune DistilBERT

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

trainer = Trainer(
    model=model,
    args=training_args,

    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)

print("\nFINE-TUNING DISTILBERT")

start = time.time()

trainer.train()

distilbert_train_time = time.time() - start


# 10. Evaluate DistilBERT

results = trainer.evaluate()

distilbert_accuracy = results["eval_accuracy"]
distilbert_f1 = results["eval_macro_f1"]

# Measure average inference time per sample
inference_dataset = val_tokenized.select(range(200))

start = time.time()

trainer.predict(inference_dataset)

distilbert_inference_time = (
    time.time() - start
) / len(inference_dataset)


# 11. Save model and tokenizer

trainer.save_model("./saved_model")
tokenizer.save_pretrained("./saved_model")

print("\nModel saved successfully!")


# 12. Comparison table

comparison = pd.DataFrame({
    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],

    "Accuracy": [
        tfidf_accuracy,
        distilbert_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        distilbert_f1
    ],

    "Training Time (seconds)": [
        tfidf_train_time,
        distilbert_train_time
    ],

    "Inference Time (seconds/sample)": [
        tfidf_inference_time,
        distilbert_inference_time
    ]
})

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print("\nComparison saved to model_comparison.csv")
