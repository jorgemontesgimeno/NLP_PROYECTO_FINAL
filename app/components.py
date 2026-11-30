def prediction_md(result):
    p=result["prediction"]
    conf=f"{p['confidence']:.3f}" if p.get("confidence") is not None else "No disponible"
    return f"**Intención:** {p['intent']}\n\n**Categoría:** {p.get('category') or 'Sin mapear'}\n\n**Departamento:** {p.get('department') or 'Sin mapear'}\n\n**Confianza:** {conf}"

def tickets_md(result):
    rows=result.get("similar_tickets",[])
    return "\n\n".join(f"### Ticket {i} (similitud {r['similarity']:.3f})\\n**Consulta:** {r['text']}\n**Intención:** {r['intent']}\n**Respuesta:** {r.get('response','No disponible')}" for i,r in enumerate(rows,1)) or "Sin resultados."

def rag_md(rag):
    if rag is None: return "RAG no configurado."
    return f"**Respuesta:** {rag['answer']}\n\n**Fuentes:** {', '.join(rag['sources']) or 'Ninguna'}\n\n**Derivar:** {rag['escalate']}"
