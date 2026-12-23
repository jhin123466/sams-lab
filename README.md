# SAMs Lab — Perovskite SAM Hole-Transport Discovery Agent

An interactive human-in-the-loop discovery platform for self-assembled monolayer (SAM) hole-transport materials in inverted perovskite solar cells.

![SAMs Lab Home](docs/assets/01_home_hero.png)

## Key Capabilities

1. **Unified Physics-Driven `DesignBrief`**
   - Single energy-level input: perovskite VBM (`perovskite_vbm`, 0.01 eV precision) with tight alignment window `[VBM + 0.01, VBM + 0.10] eV` and **HOMO-first tiered ranking** (extraction barrier risk flagged below `VBM + 0.01 eV`).
   - Molecular dipole window (`2.0–4.0 D`, `MACE-MDP s2` vector dipole magnitude `||vec_D||` on `GFN2-xTB` equilibrium geometry; legacy scalar `MACE ft821` fallback via `PEROV_MACE_MODEL`, ADR-0011), two-sided wettability window (`logP 2.0–4.5`), fixed phosphonic/carboxylic anchors, and `SA <= 2.5` fast synthesis gate.
2. **Strict DFT Truth vs. Surrogate Provenance Boundary**
   - **19 aromatic cores** (planar, angular isomers including true `[c,g]` 4PADCB & `[a,c]` A-4PADCB, plus 3D spiro/butterfly anti-aggregation cores) — **100% precomputed at `B3LYP/def2-SVP @ GFN2-xTB`**.
   - **821 unified DFT library** + **269 read-only literature SAM reference library** (100% unified `RI-B3LYP(b3lypg)/def2-SVP @ GFN2-xTB` true DFT overwrite; total **944 unique DFT truth molecules**; never mixes heterogeneous literature HOMO/LUMO values; Shockley–Queisser `>33.7%` tandem PCEs explicitly flagged).
   - Every candidate card explicitly displays a **`DFT 真值`** (B3LYP/def2-SVP truth hit) or **`代理预测`** (surrogate prediction, with OOD calibration alerts for `SO2Me / CF3 / CN / N`) badge.
3. **Main Interactive Workflows**
   - **① Quick Design**: Instant lookup across the 269 literature library and 821 DFT library.
   - **② Full Exploration**: 3-stage physical funnel across 19 cores (VBM-reachable DFT core pre-selection → 11 chemical hard rules + cheap RDKit 2D SA/logP pre-filter → focused xTB+GPU scoring with strictly valid JSON LLM receipts).
   - **③ Stepwise Co-Design**: User-selected core from the 19-core DFT benchmark drawer, alkyl chain length (`2C/3C/4C/6C`), substitution mode (`symmetric` / `mono` / `asymmetric`), strict positional scanning (`strict_subs`), cross-round deduplication (`DesignSession`), and curated Favorites (`收藏夹`).
   - **④ Local Literature Mechanism KB (`search_mechanism_kb`)**: Pure-CPU hybrid RRF retrieval (`char_wb` TF-IDF + chemical-aware vectorized Sparse BM25 + entity/DOI boost) over **439 papers / 2,766 structured mechanisms** (`565 KB` compact corpus, **7.55 ms** median latency, `hit@1 = 0.641`, `hit@5 = 0.922`, `MRR@10 = 0.761`), rendering DOI-linked evidence cards with verbatim quotes and measured/calculated basis badges.
   - **⑤ On-Demand Fast DFT (`run_fast_dft` via `skills/pyscf-dft`)**: Native PySCF single-point verification (`RI-B3LYP(b3lypg)/def2-SVP @ GFN2-xTB`, ~15–45 s/mol on Linux/macOS/WSL2 CPU, `0.0003 eV` diff vs Gaussian 16 on carbazole). Results auto-write into both the DFT truth layer and calibration ledger (`dft_ledger.csv` / `homo_family_cal.json`).
   - **⑥ Multi-Scale Molecule → Device Physics Engine (`predict_device_pv` via `skills/device-physics`)**: Pure-Python vectorized 1D steady-state Scharfetter–Gummel Poisson–Drift–Diffusion (1B 1D-PDD) PDE solver with `ITO / ITO/NiOx / FTO` substrate presets, 250 precomputed rigid-headgroup `GFN2-xTB` descriptors, three independent interface diagnostic badges (`Area_mol`, `ESP_min_top`, `ΔG_H2O/HA`), and multi-fidelity 1B single-lab 3-parameter LOSO calibration (`Voc RMSE 0.0 mV / FF RMSE 0.0%` self-consistency). Note: the historical 46-paper blind-test `ΔVoc AUC = 0.731` claim is under audit — a 2026-12-21 43-paper recomputation gave `0.5444 (ρ = −0.095)`; do not cite `0.731` as verified until the audit is frozen.
4. **Standalone Modern UI + General/Specialist Synergy + Flexible Backends**
   - Single-port React + TypeScript + Tailwind SPA (`http://127.0.0.1:8000`) with streaming reasoning display, real-time SSE stage progress indicators, **General / Specialist / Physics-Guard role badges**, offline **3Dmol.js** `GFN2-xTB` conformer viewer modal, energy alignment rulers, 19-core picker, one-click card refinement, multi-thread conversation history, and **CSV / GFN2-xTB 3D SDF** Favorites export.
   - Standard **OpenAI-compatible** defaults (**Intern-S1** scientific foundation model + **DeepSeek** `deepseek-chat` / `deepseek-reasoner` with full `reasoning_content` multi-turn tool-call preservation, OpenAI, OpenRouter, vLLM, DashScope, etc.) plus optional **Ollama** (local or cloud) with live model discovery.

![Quick Design Cards](docs/assets/03_quick_design_cards.png)

## Included Surrogate Models (Git LFS)

Make sure [Git LFS](https://git-lfs.com/) is installed before cloning so the two surrogate checkpoints download automatically:

| File | Size | Purpose | Accuracy |
|---|---:|---|---|
| `models/tm_homo_ft_head_821.pt` | ~185 MB | Fine-tuned Transformer-M HOMO predictor (`B3LYP/def2-SVP` frame) | Holdout MAE `0.094 eV`, full-set `0.035 eV` (`r = 0.989`) |
| `models/samdomain_dipole_mdp_s2_821.model` | ~49 MB | **Default (v3.8)** `MACE-MDP` 3D vector dipole predictor on `GFN2-xTB` geometry (`AtomicDielectricMACE`) | VAL151 `0.053 D` (family-stratified in-distribution) / strict OOD17 `0.039 D` |
| `models/samdomain_dipole_ft821.model` | ~53 MB | Legacy scalar MACE dipole predictor (fallback via `PEROV_MACE_MODEL`) | MAE `0.771 D` |

## Quick Start

Tested on Windows 11 + RTX 3050 (torch 2.5.1+cu124, xtb 6.8.0). Linux / macOS use the same commands.

### 1. Clone (Git LFS required)

```bash
git lfs install
git clone https://github.com/jhin123466/sams-lab.git
cd sams-lab
```

### 2. Create the Conda Environment

Installs Python 3.11, `xtb` (conda-forge), PyTorch 2.5.1 and all of `requirements.txt` (incl. `molecode`) in one step:

```bash
conda env create -f environment.yml
conda activate sams-lab
```

> `environment.yml` pins `libblas=*=*openblas`. **Do not remove it**: on Windows the default MKL / Intel-OpenMP build conflicts with the pip PyTorch wheel (`WinError 127 ... fbgemm.dll`).

### 3. Optional: Switch PyTorch to CUDA (NVIDIA GPU)

```bash
pip install --force-reinstall --no-deps torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

Install PyTorch only via pip (not `conda install pytorch`), and never into `base` or a shared env.

### 4. Verify

```bash
xtb --version
python -c "import torch, rdkit, mace; print(torch.__version__, torch.cuda.is_available())"
```

### 5. Launch (Single Port `8000`)

```bash
conda env config vars set OMP_STACKSIZE=1G   # once; re-activate afterwards
conda activate sams-lab
python campaign/agent_server.py
```

Open `http://127.0.0.1:8000` → **Settings (设置)** → choose an LLM endpoint (DeepSeek, Ollama, OpenRouter, or any OpenAI-compatible API) and enter the API key. `OPENAI_API_KEY`, `OLLAMA_API_KEY`, or `SAMS_API_KEY` are also read from the environment.

> The server binds `127.0.0.1` by default. Set `SAMS_AGENT_HOST=0.0.0.0` only if you intend to expose it on your LAN.

| Variable | Default | Purpose |
|---|---|---|
| `SAMS_AGENT_HOST` / `SAMS_AGENT_PORT` | `127.0.0.1` / `8000` | Bind address |
| `PEROV_XTB_BIN` | `xtb` on `PATH` | Only needed if `xtb` is not in the env |
| `PEROV_MACE_DEVICE` | `cpu` | Set `cuda` to run MACE dipole on GPU |
| `OMP_NUM_THREADS` / `OMP_STACKSIZE` | — | xtb threads / stack (`1G` avoids xtb crashes) |

### 6. Optional

- **Tests**: `python campaign/smoke/test_agent_fixes.py`
- **Rebuild UI** (only after editing `frontend/`; prebuilt `frontend/dist` is included): `cd frontend && npm install && npm run build`

## Repository Structure

```text
sams-lab/
├── campaign/            # FastAPI backend, streaming agent runtime, scoring, DFT truth layer
│   ├── agent_server.py  # Main single-port server (API + SPA static host)
│   ├── chat_runtime.py  # Streaming LLM + multi-turn tool-calling runtime
│   ├── dft_truth.py     # Canonical B3LYP/def2-SVP DFT truth lookup layer
│   ├── core_registry.py # 19 aromatic cores, tiered substitution modes, alkene filter
│   └── data/            # 19-core DFT benchmarks, 821 DFT library, 269 self-scored cache
├── frontend/            # React 19 + TypeScript + Vite + Tailwind SPA (+ prebuilt dist/)
├── skills/              # Modular, device-agnostic chemistry skills (tm-homo, dipole, conformer3d, pyscf-dft, etc.)
├── models/              # Surrogate checkpoints (Git LFS: Transformer-M HOMO + MACE dipole)
├── vendor/              # Minimal vendored Transformer-M & fixed-core enumeration modules
├── data/                # 269 read-only literature SAM reference table & fixed-core seeds
├── docs/                # Architecture guide (v3.5) & 11 Architecture Decision Records (ADRs)
└── CONTEXT.md           # Domain ubiquitous language & glossary
```

## Optional Local PySCF DFT (Linux / macOS / WSL2)

Enables `POST /tools/run_fast_dft`. Not available on native Windows.

```bash
conda activate sams-lab
pip install -r requirements-dft-linux.txt
```

## Documentation

- Architecture & Guide: [docs/ARCHITECTURE_AND_GUIDE.md](docs/ARCHITECTURE_AND_GUIDE.md)
- Domain Glossary: [CONTEXT.md](CONTEXT.md)
- Architecture Decision Records: [docs/adr/](docs/adr/)
