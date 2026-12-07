# Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

**ADAGE** uses an LLM to evolve auto-bidding algorithms as **Blueprint Graphs**.
Each candidate is trained and evaluated offline. An evolving **Wiki** records
designs and results to guide subsequent generations. See the [project blog](https://1hhix.github.io/ADAGE.github.io/) for the method and examples.

<p align="center">
  <img src="assets/adage_overview.png" width="880" alt="Four stages of ADAGE: parent selection, child blueprint generation, policy evaluation, and Wiki updates.">
</p>

<details>
<summary><strong>Method comparison</strong> — expert design, code-level evolution and ADAGE</summary>

<p align="center">
  <img src="assets/adage_teaser.png" width="880" alt="Comparison of expert design, code-level evolution, and Blueprint Graph evolution for auto-bidding.">
</p>

</details>

## Installation

Use Python 3.9 or later and a Unix shell with `bash`. Start in the directory where you want to clone ADAGE.

```bash
git clone https://github.com/alimama-tech/ADAGE.git
cd ADAGE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

### 1. Prepare the data

Download and prepare the AuctionNet AIGB-track data with [prepare_data.py](task/auctionnet/prepare_data.py):

```bash
python task/auctionnet/prepare_data.py --dataset dense
```

For sparse rewards, use `--dataset sparse`. Each setting downloads three
trajectory archives and four traffic archives, then merges CSVs with one header
while preserving the original data values.

| Dataset | Configuration | Output directory |
| :--- | :--- | :--- |
| `dense` (standard rewards) | [`evolve_config.yaml`](task/auctionnet/evolve_config.yaml) | `auctionnet_env/data/` |
| `sparse` | [`evolve_config_sparse.yaml`](task/auctionnet/evolve_config_sparse.yaml) | `auctionnet_env/data_sparse/` |

The script creates:

```text
auctionnet_env/data/                  # data_sparse/ for sparse rewards
├── trajectory/
│   └── trajectory_data_all.csv        # merged training trajectories
└── traffic/
    ├── period-7.csv … period-13.csv    # individual traffic periods
    └── period-x.csv                   # merged evaluation traffic
```

The supplied configurations use the two merged CSVs. To evaluate a single period, set `eval_data_path` to its traffic CSV. To store data elsewhere, pass `--data-dir /path/to/data` and update `data_path` and `eval_data_path` in the configuration.

<details>
<summary>Use downloaded archives</summary>

ZIP files are cached in the output directory's `.downloads/` folder. To use an existing archive directory:

```bash
python task/auctionnet/prepare_data.py --dataset dense \
  --archives-dir /path/to/zips --offline
```

</details>

### 2. Configure the LLM

Use a provider that supports streaming Chat Completions. Set its base URL, API key and model ID:

```bash
export OPENAI_BASE_URL="https://your-provider.example/v1"
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="your-model-id"
```

The model serves blueprint evolution, Wiki updates and search analysis.
Alternatively, set `llm.model` in the configuration. Set `llm.max_tokens` to an
output limit supported by your provider; `OPENAI_MAX_TOKENS` overrides it.
Responses cut short by that limit are rejected. Increase the limit if this occurs.

<details>
<summary>Use multiple models</summary>

Pass `--llm_models model-a model-b` or set `llm_models: ["model-a", "model-b"]` in YAML. All models share the configured endpoint.

| Calls | Model priority |
| :--- | :--- |
| Blueprint generation and repair | CLI `--llm_models` → YAML `llm_models` → `OPENAI_MODEL` → YAML `llm.model` |
| Wiki and search | `OPENAI_MODEL` → YAML `llm.model` → first evolution model |

</details>

### 3. Run evolution

```bash
python -m runner.evolve_runner \
  --config task/auctionnet/evolve_config.yaml \
  --device cuda --workspace_dir workspace/auctionnet
```

For sparse rewards, select `evolve_config_sparse.yaml`.
The defaults are **100 mutation generations** after the seed and
**10,000 training steps** per generation.

| Option | Effect |
| :--- | :--- |
| `--num_generations N` | Set the number of mutation generations |
| `--num_generations 0` | Train and evaluate only the seed; no LLM required |
| `--device cpu` | Run on CPU |

### 4. Explore a run

Run artifacts are saved in the chosen workspace:

```text
workspace/auctionnet/
├── generations/       # blueprints, checkpoints and metrics
├── evolution_wiki/    # accumulated knowledge
└── logs/              # evolution logs
```

Generate the interactive HTML views:

```bash
python visualize.py workspace/auctionnet --no-live
python graph_wiki_visualize.py workspace/auctionnet
```

## License

[Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution of adapted components.
