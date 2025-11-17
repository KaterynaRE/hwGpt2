from transformers import  AutoTokenizer, AutoModelForCausalLM

#попередньо навченна модель
model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
#print(tokenizer)

#подивитись інфо про модель
#print(model.summary())
#print(model)

#print(model._version())

#Текст запиту (початок фрази)
prompt = "Write a code 'Hello World' in python"

#Перетворення тексту у вектори(токенізація вхідних даних)
inputs = tokenizer(prompt, return_tensors="pt")

#генерація продовження тексту
'''
outputs = model.generate(
    **inputs,
    max_new_tokens=50,
    temperature=0.8,
    top_p=0.9,
    do_sample=True,
    repetition_penalty=1.2,
)
'''
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    #креативність
    temperature=0.9,
    top_p=0.9,
    # дозволення випадковості
    do_sample=True,
    repetition_penalty=1.2,
)

#декодування з токенів у текст
generated_text = tokenizer.decode(
    outputs[0], skip_special_tokens=True)

#отримаємо текст сгенерований
print(f"text new: {generated_text}")


