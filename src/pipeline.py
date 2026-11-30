from src.classification import TicketClassifier
from src.semantic_search import TicketSearch
from src.rag import generate_answer

class CustomerSupportPipeline:
    def __init__(self,classifier,ticket_search,document_retriever=None):
        self.classifier,self.ticket_search,self.document_retriever=classifier,ticket_search,document_retriever
    @classmethod
    def from_paths(cls,model_path,mapping_path,index_path,document_retriever=None):
        return cls(TicketClassifier(model_path,mapping_path),TicketSearch.load(index_path),document_retriever)
    def run(self,message,top_k=3,use_intent_filter=False):
        pred=self.classifier.predict(message)
        tickets=self.ticket_search.search(message,top_k,pred["intent"] if use_intent_filter else None)
        rag=None
        if self.document_retriever:
            rag=generate_answer(message,self.document_retriever.retrieve(message))
        return {"prediction":pred,"similar_tickets":tickets,"rag":rag}
