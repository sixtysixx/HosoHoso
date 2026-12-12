import torch
from unsloth import FastModel
from peft import PeftModel

model, tokenizer = FastModel.from_pretrained(
    model_name="prithivMLmods/Inkling-2-Mini-pi-adapted-abliterated",
    max_seq_length=512,
    load_in_4bit=True,
    full_finetuning=False,
    offload_layers=13,
    trust_remote_code=True,
    use_kernels=False,
)
model = PeftModel.from_pretrained(model, "artifacts/adapter")
model.eval()
msgs = [{"role": "user", "content": "Write a haiku about autumn leaves."}]
text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=0.9)
inputs = tokenizer(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=96, temperature=1.0, do_sample=True)
decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
print("===GENERATION===")
print(decoded[:2000])
print("===OK===")
