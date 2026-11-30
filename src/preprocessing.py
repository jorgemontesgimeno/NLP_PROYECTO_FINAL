import re, unicodedata
import pandas as pd

def clean_text(text):
    if pd.isna(text): return ""
    text = unicodedata.normalize("NFKC", str(text).strip().lower())
    return re.sub(r"\s+", " ", text)

def prepare_ticket_dataframe(df, text_col="instruction", intent_col="intent", category_col="category", response_col="response"):
    required = [text_col, intent_col, category_col]
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Faltan columnas: {missing}. Disponibles: {df.columns.tolist()}")
    rename = {text_col:"text", intent_col:"intent", category_col:"category"}
    if response_col in df.columns: rename[response_col] = "response"
    out = df.rename(columns=rename).copy()
    cols = ["text","intent","category"] + (["response"] if "response" in out.columns else [])
    out = out[cols].dropna(subset=["text","intent","category"])
    out["text"] = out["text"].map(clean_text)
    return out[out.text.str.len() > 0].reset_index(drop=True)
