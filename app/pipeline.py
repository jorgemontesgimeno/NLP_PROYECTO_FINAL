from src.rag import generate_answer


# Pipeline de atención al cliente: clasificación, búsqueda de tickets similares y respuesta con RAG.

class CustomerSupportPipeline:

    # Recibe el clasificador, el buscador de tickets y el recuperador de documentos ya cargados.

    def __init__(self, classifier, ticket_search, document_retriever):
        self.classifier, self.ticket_search, self.document_retriever = classifier, ticket_search, document_retriever

    # Clasifica el mensaje, busca los top_k tickets más parecidos y genera la respuesta con el RAG.

    def run(self, message, top_k=3):
        pred = self.classifier.predict(message)
        tickets = self.ticket_search.search(message, top_k)
        rag = generate_answer(message, self.document_retriever.retrieve(message))
        return {"prediction": pred, "similar_tickets": tickets, "rag": rag}
