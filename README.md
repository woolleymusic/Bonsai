<p align="center">
  <a href="https://github.com/woolleymusic/Bonsai/releases/download/v0.2.0/bonsai-angel-blade-v2-web-720p.mp4">
    <img src="docs/images/bonsai-reel.gif" width="100%" alt="BONSAI animated preview reel">
  </a>
</p>

# BONSAI

**An interactive 3D neural anatomy and structured pruning studio for language models.**

Most people talk about pruning, distillation, or what happens inside a language model as abstract
math. BONSAI turns real weight and activation telemetry into an explorable 3D instrument, built
so anyone can open a model, run calibration tests through it, peel unused weights away, and watch
live data reshape the circuits inside.

> **Try it live in your browser (no install):** [**woolleymusic.github.io/Bonsai**](https://woolleymusic.github.io/Bonsai/)  
> **Watch the full 3:14 film with sound:** [**BONSAI x Angel Blade (MP4)**](https://github.com/woolleymusic/Bonsai/releases/download/v0.2.0/bonsai-angel-blade-v2-web-720p.mp4)  
> Ships with real pre-extracted telemetry from **Qwen2.5-0.5B-Instruct** (`29,232` prunable weight groups across `24` layers) scored on both **Python code** and **English prose** so you can switch tasks and compare circuits live.

---

## Built as an ode to the open community

BONSAI exists because of incredible open community work. Rather than starting from a blank page,
the goal was to take ideas people shared in the open, expand their visual depth, and build one
cohesive environment where someone who has never pruned a model can get pulled in visually and
learn how every layer works.

- **Kat Zhang** ([@thepoetengineer](https://x.com/thepoetengineer), *The Culture*): visual inspiration for the 3D Strands architecture, opaque wireframe cubes, and the 24-layer spawning Layer Field.
- **Lyra C** ([@_lyraaaa_](https://x.com/_lyraaaa_), [`neuron-explorer`](https://github.com/lyramakesmusic/neuron-explorer)): inspiration for the 3D Layer Sheets perspective view and the neuron panel key.
- **CleanJepa** ([`HappyFox001/CleanJepa`](https://github.com/HappyFox001/CleanJepa)): spectral effective-rank and representation collapse diagnostics for pruning and recovering models on small GPUs.

### Built by

Directed by **Charlie** ([@woolleymusic](https://github.com/woolleymusic)) with the agent crew: **Claudius** (Claude, extraction pipeline, keep-mask parity, and core scaffolding), **Castor** (Gemini, WebGL2 5-view studio overhaul, shaders, 24-tower Layer Field, and cinema flight engine), and **Codius** (Codex, camera continuity, depth occlusion, and encode review).

---

## What you can explore

BONSAI has five synchronized views of the same model. Every dot, cube, cable, and metric is backed
by real **Wanda**, **Weight Magnitude**, **Empirical-Fisher Taylor**, and **CleanJepa spectral**
telemetry, running in pure WebGL2 with zero external JS dependencies.

### 01 · Dissect & Live Task Switch

Every particle is a real MLP channel group or Attention KV head group, clustered by what fires
together. Scrub the Vernier threshold bar (`τ`) to watch redundant ballast peel away while the
living circuit stays locked in the center, switch tasks in-place (`code_python` / `prose_english`)
to see which circuits change under different data, or split the chamber into unused vs. active mass.

![BONSAI Dissect Instrument & Live Task Switch](docs/images/instrument-dissect.jpg)

Click any particle to inspect its Wanda, Magnitude, and Taylor scores, trace its **3-hop
co-activation subcircuit** with travelling signal packets, and press `P` to pull that circuit clean
out of the cloud.

![3-Hop Subcircuit Connection Trails](docs/images/subcircuit-trails.jpg)

### 02 · Layer Sheets

Arranges all layers (`L0` to `L23`) as 24 perspective planes in depth, with MLP channel grids
filling each sheet and protected Attention KV head rails down the right edge.

### 03 · Strands & Layer Field

Builds the transformer from the floor up along a 4-strand residual spine into opaque-core 3D
wireframe weight cubes, crimson chandelier fans, attention helices, and sweeping canopy arches.
Switch between **Primary**, **Cathedral**, **Monolith**, and **Layer Field** (where every layer
pad `L-00` through `L-23` spawns its own data-driven tower) and fire live **Forward Pass** or
**Stress Sweep** tests straight up the architecture.

![BONSAI 3D Strands Monolith](docs/images/strands-monolith.jpg)

![BONSAI 24-Tower Layer Field](docs/images/layer-field.jpg)

### 04 · CleanJepa Spectral Lab

Concentric 3D eigen-shells track **Roy-Vetterli effective rank**, **spectral isotropy**,
**latent retention**, and **collapse risk** live as you prune, paired with an **8 to 24 GB
small-card VRAM planner** (BF16 / INT8 / INT4 + LoRA/Muon recovery) and an importer for
`CleanJepa` `eval_health.py` JSON reports. Pushing global pruning reveals the inner crimson
collapse rib cage.

![CleanJepa Spectral Effective Rank Interior](docs/images/spectral-interior.jpg)

### 05 · Anatomy Workbench

Breaks the model down into Fixed Embeddings vs. Attention KV heads vs. MLP channels, plots
inter-layer co-activation bridges across all 24 layers, and contrasts **Weight Magnitude** against
**Wanda / Taylor** (`r = 0.10`) so you can see *why* real calibration data changes what gets kept.

---

## Run it locally

### Instant viewer (uses the included Qwen2.5-0.5B bundles, no GPU needed)

```bash
git clone https://github.com/woolleymusic/Bonsai.git
cd Bonsai
python3 -m prune_viz serve
```

Open `http://127.0.0.1:8791/`.

### Extract, prune, and recover your own Hugging Face model

```bash
pip install -r requirements.txt

# Score a single task (no cut) -> writes viewer/task_<spec>.json
./task.sh specs/qwen05_prose_english.yaml

# Full roundtrip: extract -> structured cut -> LoRA recovery -> re-extract -> overlay diff
./roundtrip.sh specs/qwen05_code_python.yaml runs/code_v1 0.41
```

Pointing BONSAI at another dense Hugging Face causal LM (Qwen2.5, Qwen3, Llama 3, Mistral, Gemma)
or dataset just means adding a YAML file in [`specs/`](specs/) with your `model_id` and
`calibration.path`.

Verify JavaScript/Python parity and the end-to-end synthetic pipeline:

```bash
python3 tests/parity.py
python3 tests/smoke.py
```

---

## Controls

| Key / Input | Action |
|---|---|
| `1` to `5`, or `V` | Switch views (`Dissect`, `Sheets`, `Strands`, `JEPA Lab`, `Anatomy`) |
| `Tab` or `H` | Toggle **Zen Mode** (hide all chrome for full-viewport exploration) |
| `E` | Toggle left Parameters drawer |
| `↑` / `↓` or `Shift + wheel` | Scrub pruning threshold `τ` (`Shift + arrow` for bigger steps) |
| `X` or `[` / `]` | Dissect / expand (`Peel Unused`, `Split Chamber`, `Layer Fan`) |
| `Click` a particle, then `P` | Trace its 3-hop subcircuit and pull it out of the cloud (`Esc` returns it) |
| `S` / `Shift + S` | Cycle particle form (`bead`, `square`, `diamond`, `ring`, `dash`, `cross`) |
| `M` / `G` | Cycle importance metric (`Wanda`, `Magnitude`, `Taylor`) / `Layer rank` vs `Global` |
| `C` / `O` | Compare two tasks (`code_python` vs `prose_english`) / Before-after recovery overlay |
| `K` | Toggle Strands architecture key |
| `Space` | Pause / resume simulation |
| `Drag` / `Shift + Drag` / `Wheel` | Orbit / pan / zoom |

---

## What's next: larger & hybrid MoE models

This initial release runs on **Qwen2.5-0.5B** (24 dense layers) so the extraction loop and 3D
mechanics are fast and easy to explore on any laptop.

The next update scales the extractor and viewer to much larger hybrid architectures, starting
with **Qwen4-35B-A3B** (41 layers, 256 routed experts per layer with 8 active per token,
4-stream hyper-connections, 3:1 recurrent SSM + sparse-indexed full attention, and its 160M-row
n-gram memory offload layer).

---

## License

[MIT](LICENSE)
