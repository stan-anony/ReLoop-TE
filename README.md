# ReLoop-TE

Official PyTorch implementation of **"ReLoop-TE: From One-Shot Routing to Closed-Loop Traffic Engineering with LLMs"** (IEEE INFOCOM 2027).

ReLoop-TE adapts a pretrained Llama-3-8B backbone (first 8 blocks with LoRA on attention and FFN projections) into a closed-loop WAN traffic engineering policy. It combines structured text prompts, direct numerical tokens, and graph-temporal embeddings to decode feasible per-OD split ratios, and feeds back the induced edge utilization under the latest observed traffic matrix for iterative refinement.

## Setup

The launch script requires CUDA-enabled PyTorch and NVIDIA GPUs with native BF16 support. Use `GPU_IDS=0` for a single GPU.

```bash
conda create -n reloop-te python=3.10 -y
conda activate reloop-te
pip install -r requirements.txt
```

## Data & Backbone

The GÉANT topology (`GEANT`) has 22 nodes and 72 directed edges.

- **Traces & Topologies**: Download the WAN topologies and traffic-matrix traces (Abilene, CERNET, Nobel, GÉANT, Germany50) from <https://github.com/Y-debug-sys/LMTE/tree/master> and place each topology under `data/<Topology>/`:
  ```text
  data/<Topology>/
  ├── topology.json
  ├── <Topology>.csv
  └── paths.txt          # optional; auto-generated if absent
  ```
- **Pretrained LLM**: Download **Meta-Llama-3-8B** to `./lms/Meta-Llama-3-8B` (or pass `HF_TOKEN` for automatic loading from Hugging Face):
  ```bash
  hf download meta-llama/Meta-Llama-3-8B --local-dir ./lms/Meta-Llama-3-8B
  ```

## Usage

### Normal Traffic (Train & Evaluate)

```bash
# Default paper settings: 8 Llama-3-8B blocks, LoRA (r=16, alpha=32), K=2 refinement rounds
GPU_IDS=0,1,2,3 TOPOLOGY=GEANT NUM_PATHS=8 bash scripts/run_reloop_te.sh

# Nobel uses 4 candidate paths per OD pair
GPU_IDS=0,1,2,3 TOPOLOGY=Nobel NUM_PATHS=4 bash scripts/run_reloop_te.sh
```

### Link-Failure Evaluation

```bash
# 1. Generate a per-TM directed link-failure plan (rejection-sampled for feasibility)
python scripts/gen_failure_plan.py \
  --topology Nobel --topology-json ./data/Nobel/topology.json \
  --paths-file ./data/Nobel/paths.txt --tm-csv ./data/Nobel/Nobel.csv \
  --num-paths 4 --num-failures 1 --seed 2025 \
  --out ./plans/Nobel_f1/scenario_metadata.jsonl

# 2. Evaluate the trained checkpoint on the failure plan
GPU_IDS=0 TOPOLOGY=Nobel NUM_PATHS=4 IS_TRAINING=0 \
  ADD_FAILURES=1 NUM_FAILURES=1 PLAN_DIR=./plans/Nobel_f1 PLAN_MODE=per_tm \
  SCENARIO=failure_random_1 bash scripts/run_reloop_te.sh
```

Results (`summary.json`, `mlu_results.npy`, `online_times.npy`, `split_ratios.npy`) are written to `results/<scenario>/<topology>/<method>/`, and trainable checkpoints to `checkpoints/`. Run `python main.py --help` for all options.

The scripts report **raw MLU**. To obtain the paper's **normalized MLU**, divide each TM's raw MLU by the Optimal LP MLU for the same TM and failure scenario before aggregating across TMs.

## Structure

```text
├── main.py                      # Entry point for training & evaluation
├── scripts/
│   ├── run_reloop_te.sh         # Accelerate launch script
│   └── gen_failure_plan.py      # Directed link-failure plan generator
└── src/
    ├── model.py                 # ReLoopTEModel (multi-channel inputs, LoRA, feedback loop)
    ├── solver.py                # Training, validation, and failure-aware evaluation
    ├── prompting.py             # Structured WAN prompt builder
    ├── embedding.py             # Graph (TransformerConv) & temporal (LSTM) encoders
    ├── reprogramming.py         # Cross-attention reprogramming layer
    ├── heading.py               # Per-OD split-ratio decoder heads
    ├── objective.py             # MLU computation
    ├── build_dataloader.py      # TM sliding-window dataset & dataloaders
    ├── wan_changes.py           # Link-failure injection helper
    └── utils/                   # Data I/O, sparse matrices, early stopping, seeding
```

## Acknowledgment

The data utilities and graph-temporal encoder pipeline build upon [LMTE](https://github.com/Y-debug-sys/LMTE/tree/master) (IEEE INFOCOM 2026).

## Citation

```bibtex
@inproceedings{dou2027reloopte,
  title     = {{ReLoop-TE}: From One-Shot Routing to Closed-Loop Traffic Engineering with {LLMs}},
  author    = {Dou, Songshi and Jin, Feihu and Lin, Zheng and Guo, Zehua and Yeung, Kwan L.},
  booktitle = {Proc. IEEE INFOCOM},
  year      = {2027}
}
```

## License

Apache 2.0 (see [`LICENSE`](./LICENSE)). Pretrained Llama weights follow Meta's license.
