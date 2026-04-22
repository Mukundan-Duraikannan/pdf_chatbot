import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
loader=PyPDFLoader("Mukundan.pdf")
docs=loader.load()

splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=150)
chunks=splitter.split_documents(docs)
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorestore=FAISS.from_documents(chunks,embeddings)
vectorestore.save_local("faiss_index")

retriever=vectorestore.as_retriever(search_type="similarity",search_kwargs={"k":3})
llm=ChatGroq(api_key=os.environ["GROQ_API_KEY"],model_name="openai/gpt-oss-120b",temperature=0.3)

def rag_chat(query):
    docs=retriever.get_relevant_documents(query)
    context="\n\n".join([doc.page_content for doc in docs])
    prompt=f"""
    Answer based on the context given below

    Context
    {context}

    Question
    {query}
    """
    response=llm.invoke(prompt)
    return response.content
