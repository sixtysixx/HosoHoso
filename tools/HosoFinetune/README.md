# HosoFinetune

Knowledge-injection fine-tuning tools for Hugging Face checkpoints.

- `knowledge_data.py`: build train/val JSONL from SFT parquet and wiki text.
- `train_knowledge.py`: QLoRA training, merge, and adapter export.
- `knowledge_pipeline.py`: end-to-end data -> QLoRA -> GGUF -> compression.
- `mergekit_stage.py`: merge helper.

```sh
python tools/HosoFinetune/train_knowledge.py --model path/to/hf-snapshot \
  --train data/train.jsonl --val data/val.jsonl --out out/adapter \
  --export-dir out/merged --max-steps 50
```

Docs: [fine-tuning](../docs/compression/finetune.md),
[Qwen4 guide](../docs/guides/finetune_qwen4_hosohoso.md), `notebooks/`.
