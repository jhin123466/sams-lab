# SAMs Lab — Perovskite SAM Hole-Transport Discovery Agent

An interactive human-in-the-loop discovery platform for self-assembled monolayer (SAM) hole-transport materials in inverted perovskite solar cells.

![SAMs Lab Home](docs/assets/01_home_hero.png)

## Key Capabilities

1. **Unified Physics-Driven `DesignBrief`**
   - Single energy-level input: perovskite VBM (`perovskite_vbm`, 0.01 eV precision) with tight alignment window `[VBM + 0.01, VBM + 0.10] eV` and **HOMO-first tiered ranking** (extraction barrier risk flagged below `VBM + 0.01 eV`).
   - Molecular dipole window (`2.0–4.0 D`, scalar `MACE ft821` on `GFN2-xTB` equilibrium geometry), two-sided wettability window (`logP 2.0–4.5`), fixed phosphonic/carboxylic anchors, and `SA <= 2.5` fast synthesis gate.
2. **Strict DFT Truth vs. Surrogate Provenance Boundary**
   - **19 aromatic cores** (planar, angular isomers including true `[c,g]` 4PADCB & `[a,c]` A-4PADCB, plus 3D spiro/butterfly anti-aggregation cores) — **100% precomputed at `B3LYP/def2-SVP @ GFN2-xTB`**.
   - **821 unified DFT library** + **269 read-only literature SAM reference library** (100% unified `RI-B3LYP(b3lypg)/def2-SVP @ GFN2-xTB` true DFT overwrite; total **944 unique DFT truth molecules**; never mixes heterogeneous literature HOMO/LUMO values; Shockley–Queisser `>33.7%` tandem PCEs explicitly flagged).
   - Every candidate card explicitly displays a **`DFT 真值`** (B3LYP/def2-SVP truth hit) or **`代理预测`** (surrogate prediction, with OOD calibration alerts for `SO2Me / CF3 / CN / N`) badge.
3. **Four Main Interactive Workflows**
   - **① Quick Design**: Instant lookup across the 269 literature library and 821 DFT library.
   - **② Full Exploration**: 3-stage physical funnel across 19 cores (VBM-reachable DFT core pre-selection → 11 chemical hard rules + cheap RDKit 2D SA/logP pre-filter → focused xTB+GPU scoring with strictly valid JSON LLM receipts).
   - **③ Stepwise Co-Design**: User-selected core from the 19-core DFT benchmark drawer, alkyl chain length (`2C/3C/4C/6C`), substitution mode (`symmetric` / `mono` / `asymmetric`), strict positional scanning (`strict_subs`), cross-round deduplication (`DesignSession`), and curated `Shortlist`.
   - **④ Local Literature Mechanism KB (`search_mechanism_kb`)**: Pure-CPU hybrid RRF retrieval (`char_wb` TF-IDF + chemical-aware vectorized Sparse BM25 + entity/DOI boost) over **439 papers / 2,766 structured mechanisms** (`565 KB` compact corpus, **7.55 ms** median latency, `hit@1 = 0.641`, `hit@5 = 0.922`, `MRR@10 = 0.761`), rendering DOI-linked evidence cards with verbatim quotes and measured/calculated basis badges.
   - **⑤ On-Demand Fast DFT (`run_fast_dft` via `skills/pyscf-dft`)**: Native PySCF single-point verification (`RI-B3LYP(b3lypg)/def2-SVP @ GFN2-xTB`, ~15–45 s/mol on Linux/macOS/WSL2 CPU, `0.0003 eV` diff vs Gaussian 16 on carbazole). Results auto-write into both the DFT truth layer and calibration ledger (`dft_ledger.csv` / `homo_family_cal.json`).
   - **⑥ Multi-Scale Molecule → Device Physics Engine (`predict_device_pv` via `skills/device-physics`)**: Pure-Python vectorized 1D steady-state Scharfetter–Gummel Poisson–Drift–Diffusion (1B 1D-PDD) PDE solver with `ITO / ITO/NiOx / FTO` substrate presets, 237 precomputed rigid-headgroup `GFN2-xTB` descriptors, three independent interface diagnostic badges (`Area_mol`, `ESP_min_top`, `ΔG_H2O/HA`), and multi-fidelity 1B single-lab 3-parameter LOSO calibration (`Voc RMSE 0.0 mV / FF RMSE 0.0%` self-consistency).
4. **Standalone Modern UI + General/Specialist Synergy + Flexible Backends**
   - Single-port React + TypeScript + Tailwind SPA (`http://127.0.0.1:8000`) with streaming reasoning display, real-time SSE stage progress indicators, **General / Specialist / Physics-Guard role badges**, offline **3Dmol.js** `GFN2-xTB` conformer viewer modal, energy alignment rulers, 19-core picker, one-click card refinement, multi-thread conversation history, and **CSV / GFN2-xTB 3D SDF** Shortlist export.
   - Standard **OpenAI-compatible** defaults (**Intern-S1** scientific foundation model + **DeepSeek** `deepseek-chat` / `deepseek-reasoner` with full `reasoning_content` multi-turn tool-call preservation, OpenAI, OpenRouter, vLLM, DashScope, etc.) plus optional **Ollama** (local or cloud) with live model discovery.

![Quick Design Cards](docs/assets/03_quick_design_cards.png)

## Included Surrogate Models (Git LFS)

Make sure [Git LFS](https://git-lfs.com/) is installed before cloning so the two surrogate checkpoints download automatically:

| File | Size | Purpose | Accuracy |
|---|---:|---|---|
| `models/tm_homo_ft_head_821.pt` | ~185 MB | Fine-tuned Transformer-M HOMO predictor (`B3LYP/def2-SVP` frame) | Holdout MAE `0.094 eV`, full-set `0.035 eV` (`r = 0.989`) |
| `models/samdomain_dipole_ft821.model` | ~53 MB | Fine-tuned MACE dipole predictor on `GFN2-xTB` geometry | MAE `0.771 D` |

## Quick Start

### 1. Clone with Git LFS

```bash
git lfs install
git clone https://github.com/jhin123466/sams-lab.git
cd sams-lab
git lfs pull
```

### 2. Create Conda Environment & Install Dependencies

Create a dedicated Conda environment with Python 3.11, `xtb` (from `conda-forge`), and all Python dependencies (including `torch`, `mace-torch`, `rdkit`, and `molecode`):

```bash
conda env create -f environment.yml
conda activate sams-lab
```

If you have an NVIDIA GPU, optionally switch PyTorch to the CUDA wheel after activation:

```bash
pip install --force-reinstall torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

### 3. Launch SAMs Lab (Single Port `8000`)

The prebuilt frontend bundle (`frontend/dist`) is included, so you can launch immediately:

```bash
python campaign/agent_server.py
```

Open **`http://127.0.0.1:8000`** in your browser, click the **Settings (设置)** icon in the top right, choose or add your LLM endpoint (DeepSeek, Ollama, OpenRouter, or any OpenAI-compatible API), and enter your API key.

> Environment variables `OPENAI_API_KEY`, `OLLAMA_API_KEY`, or `SAMS_API_KEY` are also supported automatically.

### 4. Optional: Rebuild Frontend After Editing UI

```bash
cd frontend
npm install
npm run build
```

### 5. Run Core Regression Tests

```bash
python campaign/smoke/test_agent_fixes.py
```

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
├── docs/                # Architecture guide (v3.5) & 10 Architecture Decision Records (ADRs)
└── CONTEXT.md           # Domain ubiquitous language & glossary
```

## Optional Local PySCF DFT (Linux / macOS / WSL2)

Core `requirements.txt` stays 100% cross-platform (Windows / macOS / Linux). To enable on-demand `POST /tools/run_fast_dft`, install `pyscf` in Linux, macOS, or Windows WSL2:

```bash
pip install -r requirements-dft-linux.txt
```

## Documentation

- Architecture & Guide: [docs/ARCHITECTURE_AND_GUIDE.md](docs/ARCHITECTURE_AND_GUIDE.md)
- Domain Glossary: [CONTEXT.md](CONTEXT.md)
- Architecture Decision Records: [docs/adr/](docs/adr/)
