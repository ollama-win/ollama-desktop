# ollama

Local open-weights model runtime and **Modelfile** configuration helper for **Ollama**—managing GPU layer offload across **CUDA**, **ROCm (rocBLAS)**, and **Metal**, NUMA memory pinning, and `keep_alive` context budgets.

<p align="center">
<img width="844" height="844" alt="images1" src="https://github.com/user-attachments/assets/1850ae1f-b25c-46c8-9b64-b42ae409ae73" />
<img width="897" height="585" alt="images2" src="https://github.com/user-attachments/assets/08425a02-abc3-4dbd-baa6-b906aff34c8c" />


## Modelfile & GPU Offload Helpers (Python)

- **Modelfile Generator (`ollama_ops/modelfile.py`)** — builds reproducible `FROM`, `PARAMETER num_ctx`, and `PARAMETER num_gpu` manifests.
- **Hardware Preset (`configs/gpu_layers.yaml`)** — tunes VRAM reserve, KV-cache quantization (`q8_0`), and keep-alive timers.

```bash
python -m ollama_ops.modelfile --base qwen4:35b --ctx 65536 --gpu-layers 99
```

<p align="center">
 <img width="651" height="307" alt="images3" src="https://github.com/user-attachments/assets/4849b286-c882-4be8-9588-4854c1de5094" />

<img width="626" height="319" alt="images4" src="https://github.com/user-attachments/assets/39b837a7-68c9-48d9-ba20-5d9ceeab7bac" />
<img width="676" height="295" alt="images5" src="https://github.com/user-attachments/assets/d33f398f-cd69-4526-885b-c056aadc72bb" />
