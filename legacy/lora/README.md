# NTv3-650M + LoRA (moved here on 2026-11-30)

`lora.py` and `lora.yaml` were `src/kmerbench/models/lora.py` and `configs/lora.yaml` at commit `446dcb8`. Its relative imports
(`..data`, `..train`) refer to the package as it was then: check out `446dcb8` to run it
(`python -m kmerbench run --config configs/lora.yaml`). Description: `docs/lora.md`. Never run on the 57 datasets.
