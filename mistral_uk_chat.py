from torch.cuda import device
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained("Radu1999/Mistral-Instruct-Ukrainian-SFT")
model = AutoModelForCausalLM.from_pretrained(
    "Radu1999/Mistral-Instruct-Ukrainian-SFT",
    torch_dtype = torch.float16,
    device_map = 'auto'
)

history = ""

while True:
    user_input = input("User: ")
    if user_input.lower() == "\\q":
        break
    history += f"User: {user_input}\nBot: "
    inputs = tokenizer(history, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=500,
                             do_sample=True, temperature=0.6)
    reply = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    print("Bot: ", reply.strip())
    history += f"{reply.strip()}\n"

