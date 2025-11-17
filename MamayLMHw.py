from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# --- Модель ---
MODEL_NAME = "sshleifer/tiny-gpt2"
print("завантаження моделі")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
print("wszystko dobrze")

HISTORY_FILE = "chat_historyMamayLM.txt"

try:
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = f.read()
except FileNotFoundError:
    history = ""

print("\\q щоб вийти\n")
while True:
    user_input = input("User: ")
    if user_input.lower() == "\\q":
        break
    history += f"User: {user_input}\nBot: "
    inputs = tokenizer(history, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        eos_token_id=tokenizer.eos_token_id,
    )

    reply = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

    print("Bot: ", reply.strip())

    history += f"User: {user_input}\nBot: {reply.strip()}\n"
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        f.write(history)