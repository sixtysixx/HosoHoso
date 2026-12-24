# HosoFinetune

Knowledge-injection fine-tuning and export tools.

- `knowledge_data.py` builds datasets; `train_knowledge.py` trains and exports;
  `knowledge_pipeline.py` chains data, training, GGUF conversion, and
  compression.
- Keep stage markers (`DATA_DONE`, `TRAIN_DONE`, `DONE`, `PIPELINE_DONE`) stable.
- Tests live in `tools/HosoVerify/tests/Python/`.
