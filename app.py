#!pip install -q sentence-transformers
from sentence_transformers import SentenceTransformer
import torch
import gradio as gr
from huggingface_hub import InferenceClient
import re
import gradio as gr
import json
import os
import random
from datetime import date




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
DATA_FILE = "athlete_data.json"
# --- burnout check + injury detector ---
def check_burnout():
    warnings = []
    # [-1] shows the most recent entry only. we care about how the athlete is doing right now not past history.
    if user_data["stress_levels"] and user_data["stress_levels"][-1] >= 8:
        warnings.append("Your stress level is high.")
    if user_data["sleep_hours"] and user_data["sleep_hours"][-1] < 7:
        warnings.append("You're not getting much sleep.")
    if user_data["fatigue_levels"] and user_data["fatigue_levels"][-1] >= 8:
        warnings.append("Your fatigue level is high.")
    return warnings  # empty list = nothing to flag

INJURY_KEYWORDS = ["injury", "injured", "hurt", "pain", "sore", "ache"]

def mentions_injury(text):
    text_lower = text.lower()
    # any() --> true as soon as ONE keyword is found
    return any(word in text_lower for word in INJURY_KEYWORDS)

if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "r") as f:
        user_data = json.load(f)
else:
    user_data = {
        "stress_levels": [],
        "sleep_hours": [],
        "fatigue_levels": [],
        "training_volume": [],
        "sport": "",
        "injuries": [],
        "last_checkin_date": ""
    }

def save_data():
    with open(DATA_FILE, "w") as f:
        json.dump(user_data, f, indent=2)


JOURNAL_PROMPTS = [
    "What's one thing that went well today, even if today was hard?",
    "What's weighing on you right now that you haven't said out loud?",
    "What would 'enough' look like for you today, training and everything else?",
]

BREATHING_EXERCISE = "Try this: breathe in for 4 seconds, hold for 4, exhale for 6, and repeat 5 times."

def suggest_mental_tool():
    return f"Journaling prompt: {random.choice(JOURNAL_PROMPTS)} Or try a breathing exercise: {BREATHING_EXERCISE}"

def suggest_physical_tool():
    if user_data["injuries"]:
        return "Since you mentioned an injury, stick to a light rehab routine and check in with an athletic trainer before resuming full training."
    return "Consider a short yoga or mobility session today, and scale back training volume until stress and fatigue come down."


CHECKIN_QUESTIONS = [
    ("stress", "On a scale of 1-10, how stressed or anxious do you feel today?"),
    ("sleep", "How many hours did you sleep last night?"),
    ("fatigue", "On a scale of 1-10, how physically tired do you feel?"),
    ("training", "How many minutes did you train today?"),
    ("injury", "Any pain or injuries today? (yes/no, describe if yes)"),
]

session_state = {
    "checkin_active": False,
    "checkin_step": 0,
    "pending_question": None,
}

def start_checkin(pending_question=None):
    session_state["checkin_active"] = True
    session_state["checkin_step"] = 0
    session_state["pending_question"] = pending_question
    return CHECKIN_QUESTIONS[0][1]

def handle_checkin_answer(message):
    step = session_state["checkin_step"]
    key, _ = CHECKIN_QUESTIONS[step]
    numbers = re.findall(r'\d+', message)

    if key == "stress" and numbers:
        user_data["stress_levels"].append(int(numbers[0]))
    elif key == "sleep" and numbers:
        user_data["sleep_hours"].append(float(numbers[0]))
    elif key == "fatigue" and numbers:
        user_data["fatigue_levels"].append(int(numbers[0]))
    elif key == "training" and numbers:
        user_data["training_volume"].append(int(numbers[0]))
    elif key == "injury" and not message.strip().lower().startswith("no"):
        user_data["injuries"].append(message)

    session_state["checkin_step"] += 1

    if session_state["checkin_step"] < len(CHECKIN_QUESTIONS):
        return CHECKIN_QUESTIONS[session_state["checkin_step"]][1]

    user_data["last_checkin_date"] = str(date.today())
    save_data()
    session_state["checkin_active"] = False

    warnings = check_burnout()
    flag_text = ""
    if warnings:
        flag_text = " ".join(warnings) + " " + suggest_mental_tool() + " " + suggest_physical_tool() + "\n\n"

    pending_question = session_state["pending_question"]
    session_state["pending_question"] = None

    if pending_question:
        return "Thanks for checking in!\n\n" + flag_text + answer_question(pending_question)
    if flag_text:
        return "Thanks for checking in!\n\n" + flag_text
    return "Thanks for checking in! You're looking good today."

    
def clean_response(text):
    text = text.strip()
    # if it doesn't end in sentence-ending punctuation, drop the fragment
    if text and text[-1] not in ".!?":
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 1:
            text = " ".join(sentences[:-1])
    return text
    
def answer_question(message):
    top_chunks = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    context = "\n".join(top_chunks)
    warnings = check_burnout()
    extra_context = " ".join(warnings) if warnings else "No concerns flagged right now."

    messages = [
        {
            "role": "system",
            "content": f"""You are Groff, a friendly chatbot designed to help student-athletes with burnout, stress, training balance, and overall well-being.
Answer using the Knowledge Base below, and take the athlete's current stats into account when giving advice.
If the answer is NOT in the Knowledge Base, say: "I'm sorry, I don't have information about that topic in my knowledge base. Groff is designed to support student-athletes dealing with burnout, stress, and balancing athletics with life."

Current athlete data:
- Stress levels: {user_data['stress_levels'][-5:]}
- Sleep hours: {user_data['sleep_hours'][-5:]}
- Fatigue levels: {user_data['fatigue_levels'][-5:]}
- Training minutes: {user_data['training_volume'][-5:]}
- Injuries noted: {user_data['injuries'][-3:]}
Flags: {extra_context}

Knowledge Base:
{context}
"""
        },
        {"role": "user", "content": message}
    
    ]

def respond(message, history):
    if session_state["checkin_active"]:
        return handle_checkin_answer(message)
    lower_msg = message.strip().lower()
    forced_checkin = lower_msg in ("check-in", "checkin", "daily check-in")
    today = str(date.today())
    needs_checkin = forced_checkin or user_data.get("last_checkin_date") != today
    if needs_checkin:
        pending_question = None if forced_checkin else message
        first_question = start_checkin(pending_question)
        intro = ""
        if mentions_injury(message) and not forced_checkin:
            intro += "Sorry to hear that, injuries are tough. "
        past_warnings = check_burnout()
        if past_warnings:
            intro += "Last time you checked in: " + " ".join(past_warnings) + " "
        intro += "First, let's do a quick check-in.\n\n"
        return intro + first_question
    reply = answer_question(message)
    if mentions_injury(message):
        reply = "Sorry to hear that, injuries are tough. " + reply
    return reply
    response = client.chat_completion(
        messages,
        max_tokens=250,
        temperature=0.1,
        presence_penalty=0.0,
        frequency_penalty=0.0
    )
    return clean_response(response.choices[0].message.content)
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
    )
    return clean_response(response.choices[0].message.content)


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
/* Target Gradio's built-in chatbot container background color */
.gradio-container, .chatbot {
   background-color: #A1D0FC !important;
}


/* User Bubble - Deep Navy with White Text */
.user-message, .message.user {
   background-color: #243E7D !important;
   color: white !important;
   border-radius: 20px 20px 0px 20px !important;
}


/* Bot Bubble - Soft Mint Blue with Dark Navy Text */
.bot-message, .message.bot {
   background-color: #095F92 !important;
   color: #243E7D !important;
   border-radius: 20px 20px 20px 0px !important;
}
"""





# --- GRADIO INTERFACE SETUP ---
with gr.Blocks(css=custom_css) as demo:
    # Centered Title
    gr.HTML("""
<link href="https://googleapis.com" rel="stylesheet">
<h1 style='text-align: center; color: #243E7D; font-size: 4em; font-weight: 700; font-family: "Playfair Display", serif;'>Groff</h1>
""")

    # Completely clean ChatInterface with zero style arguments to prevent crashing
    gr.ChatInterface(fn=respond)

# Inject the styles safely when launching
demo.launch
