import gradio as gr
from chatbot import rag_chat

def chat(message,history):
    response=rag_chat(message)
    return response

demo=gr.ChatInterface(fn=chat,title="RAG chatbot")

if __name__=="__main__":
    demo.launch(share=True)