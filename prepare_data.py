import json
import os
import re
import random
from razdel import sentenize

# --- НАСТРОЙКИ ---
INPUT_FILE = "raw_data/basket-12.json" # Ваш файл
NUM_SYNTHETIC = 5600 # Сколько синтетики добавить
random.seed(42)

# --- 1. ГЕНЕРАТОР СИНТЕТИКИ ---
WARRANTY_TEMPLATES = ["Гарантия на товар составляет {val} {unit}", "Производитель дает гарантию {val} {unit}"]
WARRANTY_VALS = ["12", "24", "6", "18", "36", "1"]
WARRANTY_UNITS = ["месяцев", "месяца", "года", "лет", "год"]

RETURN_TEMPLATES = ["Возврат возможен в течение {val} {unit}", "Вы можете вернуть товар в течение {val} {unit}"]
RETURN_VALS = ["14", "30", "7", "10", "21"]
RETURN_UNITS = ["дней", "дня", "суток"]

CONDITIONS = ["при условии сохранения упаковки", "при сохранении товарного вида", "если товар не был в употреблении"]

NOISE = ["Отличный выбор для дома.", "Изготовлен из качественных материалов.", "Современный дизайн."]

def generate_synthetic():
    tokens, labels = [], []
    
    # Шум
    noise = random.choice(NOISE)
    tokens.extend(noise.split()); labels.extend(["O"] * len(noise.split()))
    
    # Гарантия
    w_val, w_unit = random.choice(WARRANTY_VALS), random.choice(WARRANTY_UNITS)
    w_text = random.choice(WARRANTY_TEMPLATES).format(val=w_val, unit=w_unit) + "."
    w_tokens = w_text.split()
    for i, t in enumerate(w_tokens):
        if t == w_val: labels.extend(["B-WARRANTY"]); labels.extend(["I-WARRANTY"] * (len(w_tokens)-i-1)); break
        labels.append("O")
    tokens.extend(w_tokens)
    
    # Возврат + Условие
    r_val, r_unit = random.choice(RETURN_VALS), random.choice(RETURN_UNITS)
    c_text = random.choice(CONDITIONS)
    r_text = random.choice(RETURN_TEMPLATES).format(val=r_val, unit=r_unit) + " " + c_text + "."
    
    r_tokens = r_text.split()
    r_labels = ["O"] * len(r_tokens)
    for i, t in enumerate(r_tokens):
        if t == r_val:
            r_labels[i], r_labels[i+1] = "B-RETURN", "I-RETURN"
        if t == "условии" or t == "сохранении" or t == "товар":
            if "B-CONDITION" not in r_labels:
                r_labels[i] = "B-CONDITION"
            else:
                r_labels[i] = "I-CONDITION"
    
    tokens.extend(r_tokens); labels.extend(r_labels)
    
    # Шум
    noise = random.choice(NOISE)
    tokens.extend(noise.split()); labels.extend(["O"] * len(noise.split()))
    
    return {"text": " ".join(tokens), "tokens": tokens, "labels": labels}

print("Генерация синтетических данных...")
synthetic_data = [generate_synthetic() for _ in range(NUM_SYNTHETIC)]

# --- 2. ЧТЕНИЕ РЕАЛЬНЫХ ДАННЫХ (с черновой разметкой) ---
print(f"Чтение и разметка реальных данных из {INPUT_FILE}...")
real_data = []
KEYWORDS = ['гарант', 'возврат', 'верн', 'обмен'] # Убрали упаковку!

try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try: item = json.loads(line)
            except: continue
            
            desc = str(item.get('description', ''))
            if not desc or desc == 'None': continue
                
            for sent in [s.text for s in sentenize(desc)]:
                sent_lower = sent.lower()
                if any(kw in sent_lower for kw in KEYWORDS):
                    tokens = sent.split()
                    labels = ["O"] * len(tokens)
                    # Простейшая разметка для реальных данных
                    if 'гарант' in sent_lower:
                        for i, t in enumerate(tokens):
                            if re.match(r'^\d+', t): labels[i] = "B-WARRANTY"
                    if 'возврат' in sent_lower or 'верн' in sent_lower:
                        for i, t in enumerate(tokens):
                            if re.match(r'^\d+', t): labels[i] = "B-RETURN"
                    
                    real_data.append({"text": sent, "tokens": tokens, "labels": labels})
            
            if len(real_data) >= NUM_SYNTHETIC:
                break
except Exception as e:
    print(f"Ошибка чтения реальных данных: {e}")

print(f"Найдено реальных предложений: {len(real_data)}")

# --- 3. ОБЪЕДИНЕНИЕ И РАЗБИЕНИЕ ---
all_data = real_data + synthetic_data
random.shuffle(all_data)

train_size = int(0.7 * len(all_data))
val_size = int(0.15 * len(all_data))

train_data = all_data[:train_size]
val_data = all_data[train_size:train_size+val_size]
test_data = all_data[train_size+val_size:]

os.makedirs("data", exist_ok=True)
with open("data/train.json", "w", encoding="utf-8") as f: json.dump(train_data, f, ensure_ascii=False, indent=2)
with open("data/val.json", "w", encoding="utf-8") as f: json.dump(val_data, f, ensure_ascii=False, indent=2)
with open("data/test.json", "w", encoding="utf-8") as f: json.dump(test_data, f, ensure_ascii=False, indent=2)

print(f"Успешно сохранено: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")