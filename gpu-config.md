## GPU status

Captured Sun 13 Dec 2026, 12:22:18 (server time).

### Driver

| Item | Value |
|---|---|
| NVIDIA-SMI | 595.99.02 |
| Driver version | 595.99.02 |
| CUDA version | 13.2 |

### GPU 0

| Item | Value |
|---|---|
| Name | NVIDIA RTX PRO 6000 Blackwell |
| Bus ID | 00000000:01:00.0 |
| Persistence mode | On |
| Display active | Off |
| Temperature | 33 °C |
| Performance state | P0 |
| Power draw | 85 W of 600 W |
| Memory used | 90,088 MiB of 97,887 MiB (92%) |
| GPU utilisation | 0% |
| Compute mode | Default |
| Uncorrected ECC errors | 0 |
| MIG mode | Disabled |
| Fan | N/A |

## Machine specification

| Component | Value | Source |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blac... (name truncated) | nvidia-smi |
| VRAM total | 97,887 MiB (about 95.6 GiB) | nvidia-smi |
| VRAM in use | 90,088 MiB (92%) | nvidia-smi |
| VRAM free | 7,799 MiB (about 7.6 GiB) | nvidia-smi |
| GPU driver / CUDA | 595.99.02 / 13.2 | nvidia-smi |
| System RAM available | about 133 GiB at vLLM start-up | vLLM log |
| CPU threads seen by PyTorch | 16 | vLLM log |
| OS | Ubuntu 22.04 (jammy) | apt output |
| Python | 3.10 | pip output |
| vLLM | 0.31.0 | vLLM log |

### Processes

| PID | Type | Process | GPU memory |
|---|---|---|---|
| 6697 | Compute | VLLM::EngineCore | 89,922 MiB |

### Reading it

- **vLLM is idle and healthy:** 0% utilisation and 85 W means no request is running right now.
- **The 92% memory use is by design:** vLLM reserves about 92% of the card at start-up. The Gemma weights take roughly 23 GiB of that, and the rest is pre-allocated cache for conversation context. It does not mean the model needs 90 GiB.
- **Headroom:** about 7.8 GiB is free. To run anything else on this GPU, start vLLM with a lower `--gpu-memory-utilization` value.