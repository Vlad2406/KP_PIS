from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from razdel import sentenize

app = FastAPI(title="Warranty & Return Extraction API", version="1.0")

# Загрузка модели
MODEL_PATH = "./final_model"
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Загрузка модели...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()
print("Модель успешно загружена!")

class TextRequest(BaseModel):
    text: str

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(request: TextRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")
    
    sentences = [s.text for s in sentenize(request.text)]
    all_entities = []
    
    # 1. Извлечение сущностей моделью
    for sent in sentences:
        inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        
        predictions = torch.argmax(outputs.logits, dim=-1)[0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        current_entity = ""
        current_type = ""
        
        for token, pred in zip(tokens, predictions):
            label = model.config.id2label[pred]
            if label.startswith("B-"):
                if current_entity:
                    all_entities.append({"type": current_type, "value": current_entity.strip()})
                current_type = label[2:]
                current_entity = token.replace("##", "")
            elif label.startswith("I-") and current_entity:
                current_entity += " " + token.replace("##", "")
            else:
                if current_entity:
                    all_entities.append({"type": current_type, "value": current_entity.strip()})
                    current_entity = ""
                    current_type = ""
        
        if current_entity:
            all_entities.append({"type": current_type, "value": current_entity.strip()})

    # 2. Постобработка: приклеиваем единицы измерения к цифрам
    final_entities = []
    text_words = request.text.split()
    
    for ent in all_entities:
        val = ent["value"]
        # Если значение - это чистое число
        if val.isdigit():
            for i, word in enumerate(text_words):
                # Ищем это число в тексте (с учетом знаков препинания)
                if word.strip('.,!?') == val:
                    if i + 1 < len(text_words):
                        next_word = text_words[i+1].lower().strip('.,!?')
                        if next_word in ['год', 'года', 'лет', 'месяц', 'месяцев', 'месяца', 'день', 'дней', 'дня', 'суток', 'недель', 'недели']:
                            val = f"{val} {next_word}"
                            break
        final_entities.append({"type": ent["type"], "value": val})
    
    all_entities = final_entities

    # 3. Связывание фактов
    relations = []
    types = [e["type"] for e in all_entities]
    if "RETURN" in types and "CONDITION" in types:
        relations.append({"from_entity": "RETURN", "to_entity": "CONDITION", "type": "has_condition"})

    return {"text": request.text, "entities": all_entities, "relations": relations}