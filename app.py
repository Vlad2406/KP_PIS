import streamlit as st
import requests

st.set_page_config(page_title="Извлечение гарантий", page_icon="🛒")
st.title("🛒 Анализ карточки товара")
st.write("Введите текст, чтобы извлечь гарантии и возвраты.")

text_input = st.text_area("Текст карточки:", height=150, 
                          value="Гарантия на товар составляет 12 месяцев. Возврат возможен в течение 14 дней при сохранении упаковки.")

if st.button("Анализировать"):
    if not text_input.strip():
        st.error("Введите текст.")
    else:
        with st.spinner("Анализ..."):
            try:
                res = requests.post("http://127.0.0.1:8000/predict", json={"text": text_input})
                if res.status_code == 200:
                    data = res.json()
                    st.subheader("Извлеченные сущности:")
                    if data["entities"]:
                        for ent in data["entities"]:
                            st.success(f"**{ent['type']}**: {ent['value']}")
                    else:
                        st.info("Ничего не найдено.")
                    
                    if data["relations"]:
                        st.subheader("Связи:")
                        for rel in data["relations"]:
                            st.info(f"{rel['from_entity']} ➔ {rel['to_entity']}")
                else:
                    st.error("Ошибка API.")
            except Exception as e:
                st.error(f"Ошибка подключения: {e}")