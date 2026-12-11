import re, unicodedata
import pandas as pd

# Limpieza de textos: normalización Unicode, minúsculas y espacios.

def clean_text(text):
    if pd.isna(text): return ""
    text = unicodedata.normalize("NFKC", str(text).strip().lower())
    return re.sub(r"\s+", " ", text)
