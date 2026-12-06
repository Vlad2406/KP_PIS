import json
import torch
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorForTokenClassification
)
import evaluate

# --- 1. НАСТРОЙКИ ---
MODEL_NAME = "DeepPavlov/rubert-base-cased"
MAX_LEN = 128
BATCH_SIZE = 16 # Уменьшите до 8, если выдает ошибку Out of Memory
EPOCHS = 5

# Словарь меток
label_list = [
    "O", 
    "B-WARRANTY", "I-WARRANTY", 
    "B-RETURN", "I-RETURN", 
    "B-CONDITION", "I-CONDITION"
]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for i, label in enumerate(label_list)}

print("Загрузка данных...")
with open("data/train.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)
with open("data/val.json", "r", encoding="utf-8") as f:
    val_data = json.load(f)

# Преобразуем в формат HuggingFace Dataset
dataset = DatasetDict({
    "train": Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data)
})

# --- 2. ТОКЕНИЗАЦИЯ И ВЫРАВНИВАНИЕ МЕТОК ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"], 
        truncation=True, 
        max_length=MAX_LEN, 
        is_split_into_words=True
    )
    
    labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100) # Игнорируем паддинги
            elif word_idx != previous_word_idx:
                # Первый субтокен слова получает реальную метку
                label_ids.append(label2id[label[word_idx]])
            else:
                # Последующие субтокены получают -100
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

print("Токенизация данных...")
tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# --- 3. МЕТРИКИ (seqeval) ---
seqeval = evaluate.load("seqeval")

def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)

    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

# --- 4. ЗАГРУЗКА МОДЕЛИ ---
print(f"Загрузка модели {MODEL_NAME}...")
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

# --- 5. НАСТРОЙКА ОБУЧЕНИЯ ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Используемое устройство: {device.upper()}")

# ВАЖНО: Здесь убран logging_dir
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    fp16=torch.cuda.is_available(), 
    report_to="none"
)

# Сборщик данных для паддинга батчей
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# --- 6. ОБУЧЕНИЕ ---
print("Начинаем обучение...")
trainer.train()

# --- 7. ОЦЕНКА НА ТЕСТЕ ---
print("Оценка на тестовой выборке...")
with open("data/test.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)
test_dataset = Dataset.from_list(test_data).map(tokenize_and_align_labels, batched=True)

test_results = trainer.evaluate(test_dataset)
print("\n--- РЕЗУЛЬТАТЫ НА ТЕСТЕ ---")
print(f"Precision: {test_results['eval_precision']:.4f}")
print(f"Recall:    {test_results['eval_recall']:.4f}")
print(f"F1-score:  {test_results['eval_f1']:.4f}")

# Сохраняем итоговую модель
print("Сохранение модели в папку ./final_model...")
trainer.save_model("./final_model")
tokenizer.save_pretrained("./final_model")
print("Готово!")