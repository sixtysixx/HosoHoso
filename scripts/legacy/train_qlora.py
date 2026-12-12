# Monkeypatch AttrsDescriptor for triton/torch compat on Windows FIRST before any other imports
try:
    from triton.compiler.compiler import AttrsDescriptor
except ImportError:
    try:
        from triton.backends.compiler import AttrsDescriptor
    except ImportError:
        import triton.compiler.compiler
        class AttrsDescriptor:
            pass
        triton.compiler.compiler.AttrsDescriptor = AttrsDescriptor

import os
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

os.environ["KERNELS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"

def main():
    from unsloth import FastModel

    print("Loading abliterated/unsloth Inkling-2-Mini in 4-bit with auto offload...")
    model, tokenizer = FastModel.from_pretrained(
        model_name="prithivMLmods/Inkling-2-Mini-pi-adapted-abliterated",
        max_seq_length=512,
        load_in_4bit=True,
        full_finetuning=False,
        offload_layers=13,
        trust_remote_code=True,
        use_kernels=False,
    )

    print("Attaching LoRA adapters...")
    model = FastModel.get_peft_model(
        model,
        r=8,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=0,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )

    print("Loading dataset from data/train.jsonl...")
    dataset = load_dataset("json", data_files="data/train.jsonl", split="train")

    def formatting_prompts_func(example):
        messages = example["messages"]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    dataset = dataset.map(formatting_prompts_func)

    training_args = SFTConfig(
        output_dir="artifacts/adapter",
        max_steps=50,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="linear",
        warmup_steps=5,
        optim="adamw_8bit",
        weight_decay=0.001,
        seed=0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=5,
        report_to="none",
        max_length=512,
        dataset_text_field="text",
        packing=False,
        fp16=False,
        bf16=True,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
    )
    from unsloth.chat_templates import train_on_responses_only
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|message_user|>",
        response_part="<|message_model|>",
    )

    print("Starting QLoRA training on UltraTerminal tasks...")
    trainer.train()

    print("Saving trained adapter to artifacts/adapter ...")
    model.save_pretrained("artifacts/adapter")
    tokenizer.save_pretrained("artifacts/adapter")
    print("Training complete!")

if __name__ == "__main__":
    main()
