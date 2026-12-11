# Calcula Recall@K y MRR para evaluar cuántos resultados relevantes recupera el buscador y en qué posición aparecen.

def retrieval_metrics(relevant_by_query,retrieved_by_query,k=3):
    recalls=[]; reciprocal_ranks=[]
    for qid,relevant in relevant_by_query.items():
        relevant=set(relevant); ranked=retrieved_by_query.get(qid,[])[:k]
        recalls.append(len(relevant.intersection(ranked))/len(relevant) if relevant else 0)
        reciprocal_ranks.append(next((1/(i+1) for i,x in enumerate(ranked) if x in relevant),0))
    return {"recall_at_k":sum(recalls)/len(recalls) if recalls else 0,"mrr":sum(reciprocal_ranks)/len(reciprocal_ranks) if reciprocal_ranks else 0,"k":k}
