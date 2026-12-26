"""Посмотреть, что загрузилось: python -m scripts.show_lore"""
from app.documents import load_documents

for doc in load_documents():
    mark = "СЕКРЕТ" if doc.secret else ""
    print(f"{doc.id:16} {doc.type:10} {str(doc.location):10} {len(doc.text):4} симв. {mark}")
