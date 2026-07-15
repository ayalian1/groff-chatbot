#!pip install -q sentence-transformers
from sentence_transformers import SentenceTransformer
import torch
import gradio as gr
from huggingface_hub import InferenceClient
import re

import gradio as gr




#loading in the knowledge base
with open("knowledge.txt", "r", encoding="utf-8") as file:
  health_text = file.read()

print(health_text)

#processing base into chunks
def preprocess_text(text):
  cleaned_text = text.strip()

  chunks = cleaned_text.split("\n")

  cleaned_chunks = []

  for chunk in chunks:
    stripped_chunk = chunk.strip()
    if len(stripped_chunk) > 0:
      cleaned_chunks.append(stripped_chunk)

  print(cleaned_chunks)

  print(len(cleaned_chunks))

  return cleaned_chunks

cleaned_chunks = preprocess_text(health_text)

#creating vector embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
  chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True)

  print(chunk_embeddings)

  print(chunk_embeddings.shape)

  return chunk_embeddings

chunk_embeddings = create_embeddings(cleaned_chunks)

#similarity function
def get_top_chunks(query, chunk_embeddings, text_chunks):
  query_embedding = model.encode(query, convert_to_tensor=True)

  query_embedding_normalized = query_embedding / query_embedding.norm()
    
  chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)

  similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized)

  print(similarities)

  top_indices = torch.topk(similarities, k=3).indices

  print(top_indices)

  top_chunks = []

  for i in top_indices:
    chunk = text_chunks[i]
    top_chunks.append(chunk)

  return top_chunks

#test with queries
top_results = get_top_chunks("How does water get into the sky?", chunk_embeddings, cleaned_chunks)

print(top_results)

client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")

def clean_response(text):
    text = text.strip()
    # if it doesn't end in sentence-ending punctuation, drop the fragment
    if text and text[-1] not in ".!?":
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 1:
            text = " ".join(sentences[:-1])
    return text
    
def respond(message, history):
    top_chunks = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    context = "\n".join(top_chunks)
    
    messages = [
        {
            "role": "system",
            "content": f"""You are Groff, a friendly chatbot designed to help student-athletes with burnout, stress, training balance, and overall well-being.

Your job is to answer questions ONLY using the Knowledge Base provided below.

Rules:
- If the answer is found in the Knowledge Base, answer the user's question using that information.
- If the answer is NOT found in the Knowledge Base, do not make up an answer.
- Instead, say: "I'm sorry, I don't have information about that topic in my knowledge base. Groff is designed to support student-athletes dealing with burnout, stress, and balancing athletics with life."

Knowledge Base:
{context}
"""
        }
    ]


    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": message})

    response = client.chat_completion(
        messages,
        max_tokens=250,
        temperature=0.1,
        presence_penalty=0.0,
        frequency_penalty=0.0
    )

    reply = response.choices[0].message.content
    reply = clean_response(reply)

    return reply


custom_css = """
/* ========================================================
   1. LIGHT MODE STYLES (Default)
   ======================================================== */
/* Whole page background */
.gradio-container {
    background-color: #ffffff !important;
}

/* Chatbot container box */
.chatbot, .feed {
    background-color: #A1D0FC !important; /* Ice Blue */
    border: 1px solid #2F5288 !important;
}

/* User Message Bubble */
.user-message, .message.user {
    background-color: #243E7D !important; /* Deep Navy */
    color: #ffffff !important;
}

/* Bot Message Bubble */
.bot-message, .message.bot {
    background-color: #B6E5ED !important; /* Soft Mint Blue */
    color: #243E7D !important;
}


/* ========================================================
   2. DARK MODE STYLES (System Activated)
   ======================================================== */
@media (prefers-color-scheme: dark) {
    /* Whole page background */
    .gradio-container {
        background-color: #121212 !important;
    }

    /* Chatbot container box */
    .chatbot, .feed {
        background-color: #243E7D !important; /* Deep Navy */
        border: 1px solid #A1D0FC !important;
    }

    /* User Message Bubble */
    .user-message, .message.user {
        background-color: #A1D0FC !important; /* Ice Blue */
        color: #243E7D !important; /* Dark text for contrast */
    }

    /* Bot Message Bubble */
    .bot-message, .message.bot {
        background-color: #2F5288 !important; /* Slate Blue */
        color: #ffffff !important;
    }
}
"""


# --- GRADIO INTERFACE SETUP ---
with gr.Blocks() as demo:
    # Centered Title
    gr.HTML("""
<link href="https://googleapis.com" rel="stylesheet">
<h1 style='text-align: center; color: #243E7D; font-size: 4em; font-weight: 700; font-family: "Playfair Display", serif;'>Groff</h1>
""")

    # Completely clean ChatInterface with zero style arguments to prevent crashing
    gr.ChatInterface(fn=respond)

# Inject the styles safely when launching
demo.launch(css=custom_css)
