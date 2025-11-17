import tkinter as tk
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# --- Модель ---
MODEL_NAME = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

chat_history_ids = None
history_text = ""
HISTORY_FILE = "chat_history.txt"


# --- Генерація відповіді ---
def generate_reply():
    global chat_history_ids, history_text

    user_input = user_entry.get()
    if not user_input.strip():
        return
    user_entry.delete(0, tk.END)

    history_text += f"User: {user_input}\nBot: "

    # Параметри генерації
    max_new_tokens = int(max_tokens_entry.get())
    temperature = float(temperature_entry.get())
    top_p = float(top_p_entry.get())
    do_sample = sample_var.get()
    repetition_penalty = float(repetition_penalty_entry.get())

    # Токенізація і генерація
    new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")
    bot_input_ids = torch.cat([chat_history_ids, new_input_ids],
                              dim=-1) if chat_history_ids is not None else new_input_ids

    chat_history_ids = model.generate(
        bot_input_ids,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty
    )

    bot_reply = tokenizer.decode(chat_history_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)
    history_text += f"{bot_reply}\n"

    chat_display.config(state=tk.NORMAL)
    chat_display.insert(tk.END, f"User: {user_input}\nBot: {bot_reply}\n\n")
    chat_display.config(state=tk.DISABLED)
    chat_display.see(tk.END)

    # Запис історії у файл
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(f"User: {user_input}\nBot: {bot_reply}\n\n")


# --- GUI ---
root = tk.Tk()
root.title("DialoGPT Chat")

chat_display = tk.Text(root, height=25, width=80, state=tk.DISABLED)
chat_display.pack(padx=10, pady=10)

user_entry = tk.Entry(root, width=60)
user_entry.pack(side=tk.LEFT, padx=10)
user_entry.focus()

send_button = tk.Button(root, text="Send", command=generate_reply)
send_button.pack(side=tk.LEFT)

# --- Параметри генерації ---
params_frame = tk.Frame(root)
params_frame.pack(pady=10)

tk.Label(params_frame, text="max_new_tokens").grid(row=0, column=0)
max_tokens_entry = tk.Entry(params_frame, width=5)
max_tokens_entry.insert(0, "100")
max_tokens_entry.grid(row=0, column=1)

tk.Label(params_frame, text="temperature").grid(row=0, column=2)
temperature_entry = tk.Entry(params_frame, width=5)
temperature_entry.insert(0, "0.7")
temperature_entry.grid(row=0, column=3)

tk.Label(params_frame, text="top_p").grid(row=0, column=4)
top_p_entry = tk.Entry(params_frame, width=5)
top_p_entry.insert(0, "0.9")
top_p_entry.grid(row=0, column=5)

tk.Label(params_frame, text="do_sample").grid(row=0, column=6)
sample_var = tk.BooleanVar(value=True)
tk.Checkbutton(params_frame, variable=sample_var).grid(row=0, column=7)

tk.Label(params_frame, text="repetition_penalty").grid(row=0, column=8)
repetition_penalty_entry = tk.Entry(params_frame, width=5)
repetition_penalty_entry.insert(0, "1.1")
repetition_penalty_entry.grid(row=0, column=9)

root.mainloop()
