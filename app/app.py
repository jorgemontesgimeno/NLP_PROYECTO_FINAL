import os, gradio as gr
from pathlib import Path
from src.pipeline import CustomerSupportPipeline
from src.rag import load_and_chunk_documents, DocumentRetriever
from app.components import prediction_md,tickets_md,rag_md

ROOT=Path(__file__).resolve().parents[1]
MODEL=os.getenv("CLASSIFIER_PATH",str(ROOT/"models/logistic_regression/model.joblib"))
MAPPING=os.getenv("LABEL_MAPPING_PATH",str(ROOT/"models/label_mapping.json"))
INDEX=os.getenv("TICKET_INDEX_PATH",str(ROOT/"knowledge_base/ticket_search.joblib"))
DOCS=Path(os.getenv("DOCUMENTS_DIR",str(ROOT/"knowledge_base/documents")))
try:
    retriever=DocumentRetriever().fit(load_and_chunk_documents(DOCS)) if DOCS.exists() and any(DOCS.glob("**/*")) else None
    pipeline=CustomerSupportPipeline.from_paths(MODEL,MAPPING,INDEX,retriever)
    ERROR=None
except Exception as e:
    pipeline=None; ERROR=str(e)

def run(message,filter_intent):
    if not message or not message.strip(): return "Introduce un mensaje.","",""
    if pipeline is None: return f"Error de configuración: {ERROR}","",""
    result=pipeline.run(message,use_intent_filter=filter_intent)
    return prediction_md(result),tickets_md(result),rag_md(result["rag"])

with gr.Blocks(title="Atención al cliente e-commerce") as demo:
    gr.Markdown("# Sistema de Atención al Cliente — E-commerce")
    if ERROR: gr.Markdown(f"**Configuración pendiente:** {ERROR}")
    msg=gr.Textbox(label="Mensaje del cliente",lines=3)
    filt=gr.Checkbox(label="Filtrar tickets por intención predicha",value=False)
    btn=gr.Button("Analizar",variant="primary")
    pred=gr.Markdown(); tickets=gr.Markdown(); rag=gr.Markdown()
    btn.click(run,[msg,filt],[pred,tickets,rag])
if __name__=="__main__": demo.launch()
