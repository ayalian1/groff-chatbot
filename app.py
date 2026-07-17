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

import uuid  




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


CHAT_SESSIONS_FILE = "chat_sessions.json"

def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return " ".join(parts)
    return str(content)

def load_chat_sessions():
    if os.path.exists(CHAT_SESSIONS_FILE):
        with open(CHAT_SESSIONS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_chat_sessions(sessions):
    with open(CHAT_SESSIONS_FILE, "w") as f:
        json.dump(sessions, f, indent=2)

chat_sessions = load_chat_sessions()
def build_chat_choices():
    return [(session["title"], chat_id) for chat_id, session in chat_sessions.items()]


DATA_FILE = "athlete_data.json"
#  burnout check + injury detector 
def check_burnout():
    warnings = []
    # [-1] shows the most recent entry only
    if user_data["stress_levels"] and user_data["stress_levels"][-1] >= 8:
        warnings.append("Your stress level is high.")
    if user_data["sleep_hours"] and user_data["sleep_hours"][-1] < 7:
        warnings.append("You're not getting much sleep.")
    if user_data["fatigue_levels"] and user_data["fatigue_levels"][-1] >= 8:
        warnings.append("Your fatigue level is high.")
    return warnings  # empty list = nothing to flag

GREETING_EXAMPLES = ["hi", "hello", "hey", "hey there", "what's up", "good morning"]
ACKNOWLEDGMENT_EXAMPLES = ["ok", "okay", "thanks", "thank you", "got it", "sounds good", "cool"]
DECLINE_EXAMPLES = ["no", "nah", "not now", "stop", "cancel", "skip that"]
INJURY_EXAMPLES = ["I'm injured", "I hurt myself", "my knee hurts", "I'm in pain", "I feel sore", "I have an ache"]

GREETING_EMBEDDINGS = model.encode(GREETING_EXAMPLES, convert_to_tensor=True)
ACKNOWLEDGMENT_EMBEDDINGS = model.encode(ACKNOWLEDGMENT_EXAMPLES, convert_to_tensor=True)
DECLINE_EMBEDDINGS = model.encode(DECLINE_EXAMPLES, convert_to_tensor=True)
INJURY_EMBEDDINGS = model.encode(INJURY_EXAMPLES, convert_to_tensor=True)

INTENT_THRESHOLD = 0.6  # how close a message needs to be to "count" as that category

def matches_intent(message, example_embeddings):
    # same normalize-then-compare trick as is_answerable(), just checked
    # against a small set of example phrases instead of the knowledge base
    message_embedding = model.encode(message, convert_to_tensor=True)
    message_normalized = message_embedding / message_embedding.norm()
    examples_normalized = example_embeddings / example_embeddings.norm(dim=1, keepdim=True)
    similarities = torch.matmul(examples_normalized, message_normalized)
    return similarities.max().item() >= INTENT_THRESHOLD

def is_greeting(text):
    return matches_intent(text, GREETING_EMBEDDINGS)

def is_acknowledgment(text):
    return matches_intent(text, ACKNOWLEDGMENT_EMBEDDINGS)

def is_no(text):
    return matches_intent(text, DECLINE_EMBEDDINGS)

def mentions_injury(text):
    return matches_intent(text, INJURY_EMBEDDINGS)

NOT_FOUND_MESSAGE = (
    "I'm sorry, I don't have information about that topic in my knowledge base. Groff is designed to support student-athletes dealing with burnout, stress, and balancing athletics with life."
)
SIMILARITY_THRESHOLD = 0.3  #may change to .5 ish?

def is_answerable(message):
    query_embedding = model.encode(message, convert_to_tensor=True)
    query_embedding_normalized = query_embedding / query_embedding.norm()
    chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)
    similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized)
    return similarities.max().item() >= SIMILARITY_THRESHOLD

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

def casual_reply(message):
    messages = [
        {
            "role": "system",
            "content": "You are Groff, a friendly chatbot for student-athletes. Respond naturally and briefly to whatever the person just said."
        },
        {"role": "user", "content": message}
    ]
    response = client.chat_completion(
        messages,
        max_tokens=100,
        temperature=0.3,
    )

    return clean_response(response.choices[0].message.content)
def answer_question(message, history = None):
    top_chunks = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    context = "\n".join(top_chunks)
    warnings = check_burnout()
    extra_context = " ".join(warnings) if warnings else "No concerns flagged right now."

    messages = [
        {
            "role": "system",
            "content": f"""You are Groff, a friendly chatbot designed to help student-athletes with burnout, stress, training balance, and overall well-being.
Answer using the Knowledge Base below, and take the athlete's current stats into account when giving advice.
Rules:
- If the answer is NOT in the Knowledge Base, say: "I'm sorry, I don't have information about that topic in my knowledge base. Groff is designed to support student-athletes dealing with burnout, stress, and balancing athletics with life."
- You already have the athlete's current stats listed below. Do NOT ask them again about their sleep, stress, fatigue, training time, or injuries -- use the numbers you already have.
- Do not start your reply with a greeting or filler phrase like "Hey there!", "Of course!", "Certainly!", or "Great question!". Get straight to the answer. 




Current athlete data (use these exact numbers and scales -- do not assume a different scale):
- Stress levels, on a scale of 1-10: {user_data['stress_levels'][-5:]}
- Sleep hours (in hours): {user_data['sleep_hours'][-5:]}
- Fatigue levels, on a scale of 1-10: {user_data['fatigue_levels'][-5:]}
- Training minutes (in minutes): {user_data['training_volume'][-5:]}
- Injuries noted: {user_data['injuries'][-3:]}
Flags: {extra_context}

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
    return clean_response(response.choices[0].message.content)

JOURNAL_PROMPTS = [
    "What's one thing that went well today, even if today was hard?",
    "What's weighing on you right now that you haven't said out loud?",
    "What would 'enough' look like for you today, training and everything else?",
    "What's something that made today better?"
]

BREATHING_EXERCISE = "Try this: breathe in for 4 seconds, hold for 4, exhale for 6, and repeat 5 times."

def suggest_mental_tool():
    return f"Journaling prompt: {random.choice(JOURNAL_PROMPTS)} \n Or try a breathing exercise: {BREATHING_EXERCISE}"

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

def reset_checkin_state():
    session_state["checkin_active"] = False
    session_state["checkin_step"] = 0
    session_state["pending_question"] = None
    session_state["awaiting_continue"] = False

session_state = {
    "checkin_active": False,
    "checkin_step": 0,
    "pending_question": None,
    #True right after we ask "want to continue your check-in?" --> tells
    #handle_checkin_answer() to interpret the next message as a yes/no
    # reply instead of as another attempt at the numeric question
    "awaiting_continue": False,
}

def start_checkin(pending_question=None):
    session_state["checkin_active"] = True
    session_state["checkin_step"] = 0
    session_state["pending_question"] = pending_question
    return CHECKIN_QUESTIONS[0][1]

def handle_checkin_answer(message, history = None):
    #  waiting on a yes/no reply to "want to continue?" 
    if session_state["awaiting_continue"]:
        session_state["awaiting_continue"] = False

        if is_no(message):
            user_data["last_checkin_date"] = str(date.today())
            save_data()
            session_state["checkin_active"] = False

            # go back to OG question that was asked before the check-in interrupted them and clear check in so it doesn't ask for another check in
            pending_question = session_state["pending_question"]
            session_state["pending_question"] = None

            if pending_question:
                return "No worries, we'll skip the check-in for today.\n\n" + answer_question(pending_question)
            return "No worries, we'll skip the check-in for today."

        step = session_state["checkin_step"]
        return CHECKIN_QUESTIONS[step][1]  # re-ask the same question, unchanged

    # other option: expecting a real answer to the current question
    step = session_state["checkin_step"]
    # tell which user_data list this answer belongs to and discard the question text 
    key, _ = CHECKIN_QUESTIONS[step]
    # pull out any digits in their message (blank if there wasn't any)
    numbers = re.findall(r'\d+', message)

    #if no number response, see if they want to continue check in.
    if key in ("stress", "sleep", "fatigue", "training") and not numbers:
        session_state["awaiting_continue"] = True
        chat_reply = casual_reply(message)
        return chat_reply + "\n\nI didn't catch a number for that question though. Do you want to continue your check-in?"

    if key == "stress":
        user_data["stress_levels"].append(int(numbers[0]))
    elif key == "sleep":
        user_data["sleep_hours"].append(float(numbers[0]))
    elif key == "fatigue":
        user_data["fatigue_levels"].append(int(numbers[0]))
    elif key == "training":
        user_data["training_volume"].append(int(numbers[0]))
    elif key == "injury" and not message.strip().lower().startswith("no"):
        # anything that isn't "no" gets treated as a description worth logging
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
        flag_text = "\n".join(warnings) + "\n\n" + suggest_mental_tool() + "\n\n" + suggest_physical_tool() + "\n\n"

    pending_question = session_state["pending_question"]
    session_state["pending_question"] = None  

    if pending_question:
        #  actually answers their original question finally
        return "Thanks for checking in!\n\n" + flag_text + answer_question(pending_question)
    if flag_text:
        return "Thanks for checking in!\n\n" + flag_text
    return "Thanks for checking in! You're looking good today."

    # stress/sleep/fatigue/training all need an actual number. if we don't get one, respond to whatever they said and ask if they want to continue
    if key in ("stress", "sleep", "fatigue", "training") and not numbers:
        session_state["awaiting_continue"] = True
        chat_reply = casual_reply(message)
        return chat_reply + "\n\nI didn't catch a number for that question though — want to continue your check-in?"

    if key == "stress":
        user_data["stress_levels"].append(int(numbers[0]))
    elif key == "sleep":
        user_data["sleep_hours"].append(float(numbers[0]))
    elif key == "fatigue":
        user_data["fatigue_levels"].append(int(numbers[0]))
    elif key == "training":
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
        flag_text = "\n".join(warnings) + "\n\n" + suggest_mental_tool() + "\n\n" + suggest_physical_tool() + "\n\n"

    pending_question = session_state["pending_question"]
    session_state["pending_question"] = None

    if pending_question:
        return "Thanks for checking in!\n\n" + flag_text + answer_question(pending_question)
    if flag_text:
        return "Thanks for checking in!\n\n" + flag_text
    return "Thanks for checking in! You're looking good today."


def clean_response(text):
    text = text.strip()
    if text and text[-1] not in ".!?":
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) > 1:
            text = " ".join(sentences[:-1])
    # put each numbered list item on its own line
    text = re.sub(r'\.\s+(\d+\.\s)', r'.\n\1', text)
    return text

def respond(message, history):
    if not history:
        # brand new conversation
        reset_checkin_state()

    if session_state["checkin_active"]:
        return handle_checkin_answer(message, history)

    lower_msg = message.strip().lower()

    if is_greeting(lower_msg):
        return (
            "Hi, I'm Groff! I help student-athletes manage stress, sleep, and training load, "
            "and avoid burnout. Ask me anything about those topics!"
        )

    forced_checkin = lower_msg in ("check-in", "checkin", "daily check-in")

    if not forced_checkin and not is_answerable(message):
        return NOT_FOUND_MESSAGE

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
    reply = answer_question(message, history)
    if mentions_injury(message):
        reply = "Sorry to hear that, injuries are tough. " + reply
    return reply


custom_css = """
#groff_chatbot {
   background-color: #A1D0FC !important;
   border-radius: 16px !important;
   box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08) !important;
}

/* message bubbles - covers multiple Gradio versions */
#groff_chatbot .message.user,
#groff_chatbot [data-testid="user"] .message-content,
#groff_chatbot .user.message,
#groff_chatbot .message-wrap .user {
   background-color: #243E7D !important;
   color: white !important;
   border-radius: 20px 20px 0px 20px !important;
}

#groff_chatbot .message.bot,
#groff_chatbot [data-testid="bot"] .message-content,
#groff_chatbot .bot.message,
#groff_chatbot .message-wrap .bot {
   background-color: #095F92 !important;
   color: #FFFFFF !important;
   border-radius: 20px 20px 20px 0px !important;
}

#groff_chatbot .message.user *,
#groff_chatbot .message.bot *,
#groff_chatbot .user.message *,
#groff_chatbot .bot.message * {
   color: inherit !important;
}

/* placeholder ("Hi, I'm Groff!") - left align instead of centered */
#groff_chatbot .placeholder,
#groff_chatbot .empty,
#groff_chatbot > div:first-child {
   text-align: left !important;
   align-items: flex-start !important;
   justify-content: flex-start !important;
   padding-left: 24px !important;
}
#groff_chatbot .placeholder * {
   text-align: left !important;
}

/* example prompt buttons */
#groff_chatbot button {
   background-color: white !important;
   border: 1px solid rgba(36, 62, 125, 0.15) !important;
   border-radius: 14px !important;
   padding: 14px 18px !important;
   font-size: 15px !important;
   text-align: left !important;
   transition: transform 0.15s ease, box-shadow 0.15s ease;
}
#groff_chatbot button:hover {
   transform: translateY(-2px);
   box-shadow: 0 4px 10px rgba(36, 62, 125, 0.25);
}
"""

with gr.Blocks(css=custom_css) as demo:
    gr.HTML("""

<h1 style='text-align: center; color: #243E7D; font-size: 4em; font-weight: 700; font-family: "Playfair Display", serif;'>groff</h1>
""")

    with gr.Row():
        with gr.Column(scale=1):
            new_chat_btn = gr.Button("+ New Chat")
            chat_selector = gr.Radio(
                choices=build_chat_choices(),
                label="Your Chats",
                value=None,
            )
        with gr.Column(scale=4):
            chatbot_display = gr.Chatbot(
                elem_id="groff_chatbot",
                show_label=False,
                placeholder=(
                    "### Hi, I'm Groff! \n"
                    "I help student-athletes manage stress, sleep, and training load, and avoid burnout.\n\n"
                    "Not sure where to start? Click one of these:"
                ),
            )
            with gr.Row() as example_row:
                example_btn_1 = gr.Button("How can I manage stress before a big game?")
                example_btn_2 = gr.Button("What are some breathing exercises to help me relax?")
                example_btn_3 = gr.Button("How do I balance schoolwork and training without burning out?")
                example_btn_4 = gr.Button("What should I do if I get injured?")
                example_btn_5 = gr.Button("How can I improve my sleep as a student-athlete?")
            msg_box = gr.Textbox(placeholder="Ask a question, or type 'check-in'...")

    current_chat_id = gr.State(value=None)

    def start_new_chat():
        reset_checkin_state()
        chat_id = str(uuid.uuid4())
        chat_sessions[chat_id] = {"title": "New Chat", "messages": []}
        save_chat_sessions(chat_sessions)
        return gr.update(choices=build_chat_choices(), value=chat_id), [], chat_id, gr.update(visible=True)

    def load_selected_chat(chat_id):
        reset_checkin_state()
        if chat_id is None or chat_id not in chat_sessions:
            return [], gr.update(visible=True)
        return chat_sessions[chat_id]["messages"], gr.update(visible=False)

    def user_submit(message, history, chat_id):
        if chat_id is None or chat_id not in chat_sessions:
            chat_id = str(uuid.uuid4())
            chat_sessions[chat_id] = {"title": "New Chat", "messages": []}
        history = history + [{"role": "user", "content": message}]
        return "", history, chat_id

    def bot_turn(history, chat_id):
        user_message = extract_text(history[-1]["content"])
        reply = respond(user_message, history[:-1])
        history.append({"role": "assistant", "content": reply})
        if chat_sessions[chat_id]["title"] == "New Chat":
            chat_sessions[chat_id]["title"] = user_message[:40]
        chat_sessions[chat_id]["messages"] = history
        save_chat_sessions(chat_sessions)
        return history, gr.update(choices=build_chat_choices(), value=chat_id), gr.update(visible=False)

    new_chat_btn.click(
        start_new_chat, None, [chat_selector, chatbot_display, current_chat_id, example_row]
    )

    chat_selector.change(
        load_selected_chat, chat_selector, [chatbot_display, example_row]
    ).then(
        lambda chat_id: chat_id, chat_selector, current_chat_id
    )

    msg_box.submit(
        user_submit, [msg_box, chatbot_display, current_chat_id], [msg_box, chatbot_display, current_chat_id]
    ).then(
        bot_turn, [chatbot_display, current_chat_id], [chatbot_display, chat_selector, example_row]
    )
    for btn, prompt_text in [
        (example_btn_1, "How can I manage stress before a big game?"),
        (example_btn_2, "What are some breathing exercises to help me relax?"),
        (example_btn_3, "How do I balance schoolwork and training without burning out?"),
        (example_btn_4, "What should I do if I get injured?"),
        (example_btn_5, "How can I improve my sleep as a student-athlete?"),
    ]:
        btn.click(
            lambda history, chat_id, text=prompt_text: user_submit(text, history, chat_id),
            [chatbot_display, current_chat_id], [msg_box, chatbot_display, current_chat_id]
        ).then(
            bot_turn, [chatbot_display, current_chat_id], [chatbot_display, chat_selector, example_row]
        )

demo.launch()