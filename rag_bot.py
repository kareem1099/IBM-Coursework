from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
import gradio as gr
def get_file_chunks(file):
    docs=PyPDFLoader(file_path=file).load()
    splitter=RecursiveCharacterTextSplitter( chunk_size=500,
    chunk_overlap=50)
    splits=splitter.split_documents(docs)
    return splits

def initial_vector_store(splits,embedding):
    vector_store=Chroma.from_documents(splits,embedding)
    return vector_store

embeddings=HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)


llm = init_chat_model(
    "mistral",
    model_provider="ollama"
)

def retriverlqa(file,query):
    splits=get_file_chunks(file=file)
    db=initial_vector_store(splits=splits,embedding=embeddings)
    
    retriever=db.as_retriever()

    qa=RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=False

    )

    response=qa.invoke(query)
    return response

demo=gr.Interface(

    fn=retriverlqa,

    inputs=[gr.File(label= "upload your file"),
            gr.Text(label="Enter your question")],

    outputs=gr.Text(label="Answer")        
)

demo.launch(server_name="127.0.0.1",server_port=7826,share=True)