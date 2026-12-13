# Cosmos3-Edge Reasoner on Ascend A3

**Regression result — 4 of 4 cases passed.** The four-device test completed in 81.748 seconds with exit code 0. Prompt and response token IDs matched the single-device A3 run on every case. The single-device run also matched an independent Apple M4 MPS BF16 run. A comparable CUDA run or a matching evaluation against a published ModelScope benchmark is still pending.

This report covers [Ascend/sglang #1466](https://github.com/Ascend/sglang/issues/1466). The contribution exercises SGLang’s existing text, SigLIP2 and projector implementation through its serving interface. It adds an A3 regression and a recorder for reference comparisons.

## Environment

| Component | Value |
|---|---|
| Checkpoint | [nvidia/Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge/tree/6afc1256321c3a8e623d89be3bc5117a1e90f96b) |
| Source | [SGLang 9759145](https://github.com/sgl-project/sglang/tree/9759145300115c5da65c24d0e8b9f43afbf5c413) |
| Devices | Ascend A3, 64 GiB per device, TP1 and TP4 |
| Runtime | openEuler aarch64, Python 3.12.13, CANN 9.1.0, driver 25.5.2 |
| Libraries | PyTorch 2.10.0, torch_npu 2.10.0.post6, Transformers 5.19.0 |
| Serving | BF16, context 8192, greedy decoding, 16 new tokens maximum, graphs disabled for the registered test |

## Recorded responses

Both images were presented with the same question. The final request reused the first image after the second image and a text-only turn.

| Request | Input tokens | Image tokens | HTTP | Answer | Generated token IDs |
|---|---:|---:|---:|---|---|
| Cat image | 686 | 651 | 200 | Cat | 36575, 11 |
| Dog image | 717 | 682 | 200 | Dog | 85672, 11 |
| Text arithmetic | 31 | 0 | 200 | 17 | 1049, 1055, 11 |
| Cat repeated | 686 | 651 | 200 | Cat | 36575, 11 |

All four requests ended on EOS 11. The cold image request passed all 40 checks in the saved verification file, including the insertion of 176 visual positions and release of KV rows. Each rank received 992 keys, loaded 670 and excluded 322 generation keys. In the diagnostic run, the supervisor timed out waiting for all devices to become idle. A subsequent check confirmed release. The separate registered test recorded successful cleanup.

## Scope and limitations

The ten-question GSM8K sample scored 5/10 with zero invalid extractions. Seven responses reached the token limit. A separate flower example provisionally matched three of six actions in the publisher’s example. These small samples do not establish full benchmark parity. ACL Graph replay was observed separately. Visual attention DP failed under the tested configuration. The capacity test ran eight concurrent requests, each with 4,096 input and 256 output tokens.

## Official skill usage

The captures show the original DeepSeek Harness session for this task. DSH used the scripts and role instructions from the [official adapter distribution](https://github.com/Ascend/sglang/tree/model_adapter_skills/.agents/skills/sglang-npu-adapter). Only the relevant command panels are shown. The second and third images show two views of one command. The script’s exit status covers the adapter checks only.

### Skill name and role invocation records

![Official skill metadata and timestamped architecture, debug and validation roles](evidence/01-skill-roles.png)

### Recorded model and completed step

![Cosmos3-Edge state with last completed step 8](evidence/02-adapter-state.png)

### Final script output

![Real-weight and GSM8K checks, followed by exit code 0](evidence/03-skill-check.png)

## Reproduction

Use the two included Python files at their recorded paths in the SGLang checkout. Run the registered test from the repository root on four available A3 devices with the pinned checkpoint.

```bash
COSMOS3_EDGE_MODEL_PATH=/path/to/verified/Cosmos3-Edge \
COSMOS3_EDGE_REPORT="$PWD/npu.json" \
python test/registered/npu/vlm_models/test_npu_cosmos3_edge.py -v
```

The recorder documents the reference server launch. After capturing an equivalent CUDA run, compare the two files using the same model revision, tensor parallelism, inputs and decoding settings.

```bash
python test/manual/ascend/cosmos3_edge_accuracy.py record \
  --base-url http://127.0.0.1:30000 --device cuda --output gpu.json
python test/manual/ascend/cosmos3_edge_accuracy.py compare gpu.json npu.json
```
