import json
from collections import Counter

with open("data/train.json", "r", encoding="utf-8") as f:
    data = json.load(f)

total_tokens = 0
total_facts = Counter()
total_labels = Counter()
lengths = []

for item in data:
    tokens = item["tokens"]
    labels = item["labels"]
    
    lengths.append(len(tokens))
    total_tokens += len(tokens)
    
    for label in labels:
        total_labels[label] += 1
        if label.startswith("B-"):
            total_facts[label] += 1

print(f"Всего текстов (Train): {len(data)}")
print(f"Средняя длина предложения (токенов): {sum(lengths)/len(lengths):.1f}")
print(f"Мин/Макс длина: {min(lengths)} / {max(lengths)}")
print("\nРаспределение фактов (B-теги):")
for fact, count in total_facts.items():
    print(f"  {fact}: {count} (в среднем {count/len(data):.2f} на текст)")

print("\nРаспределение всех меток (BIO):")
for label, count in total_labels.most_common():
    print(f"  {label}: {count} ({count/total_tokens*100:.1f}%)")