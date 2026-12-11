# Causally Reliable Concept Bottleneck Models

This repository contains our **Graph Deep Learning 2026** course project for the **Paper Reproduction Challenge**.

**Team** · Ardigò Susanna · Perugini Andrea · Silvestri Arianna

We reproduced and extended *Causally Reliable Concept Bottleneck Models* (C²BM) by Giovanni De Felice, Arianna Casanova Flores, Francesco De Santis, Silvia Santini, Johannes Schneider, Pietro Barbiero, and Alberto Termine. C²BM uses a causal graph to determine how correcting a predicted concept affects downstream concepts and task predictions. [Original paper](https://arxiv.org/abs/2503.04363) · [Original implementation](https://github.com/gdefe/causally-reliable-cbm)

## What we did

- **Reproduction and audit.** We compared C²BM with five baselines on five Bayesian networks. We also ran experiments on reduced versions of Asia and Alarm, and on ColorMNIST, CUB, and CelebA. We compared ground-truth and released learned graphs, evaluated ColorMNIST under distribution shift and CelebA for causal fairness, and audited preprocessing issues. The standalone Bayesian-network experiments fit their autoencoders on the training split only.
- **Relational Message Passing (RelMP).** After testing shared and untied message-passing baselines, we introduced shared edge bases and a multiplicative input gate to improve how concept corrections propagate.
- **Relational Factor Graph (RelFG).** We used the gated mechanisms as factors on the full causal graph so diagnostic observations can inform upstream concepts, while interventions follow the direction of the causal graph. We tested this on Asia, Sachs, and Alarm and used the synthetic `ctxflip` network to evaluate context-dependent causal effects.

## Repository contents

| Path | Contents |
| --- | --- |
| [`reproduction/`](reproduction/) | Reproduction scripts, saved result logs, and benchmark figures. |
| [`extensions/`](extensions/) | RelMP and factor-graph models, experiment runners, saved results, and figures. |
| [`src/`](src/) and [`conf/`](conf/) | Model and data pipeline code, generic message-passing baselines, and Hydra experiment configurations. |
| [`learned_graphs/`](learned_graphs/) | Learned causal graphs released with the original implementation. |

The figure scripts use the saved results and require no model training.

```bash
export MPLBACKEND=Agg
python reproduction/scripts/make_reprod_figures.py
python extensions/experiments/make_figures.py
python extensions/experiments/make_new_figures.py
```

## Original training pipeline

(Tested with Python 3.12 on Ubuntu 22.04.3 LTS)


1) install dependencies with conda:
```
conda update conda
conda env create -f environment.yml
conda activate c2bm
```

2) eventually download the datasets:
download the required datasets and place them in your CACHE folder `~/.cache/c2bm/{dataset_name}/`:
    - asia: is downloaded automatically and saved in `~/.cache/c2bm/asia`
    - sachs: is downloaded automatically and saved in `~/.cache/c2bm/sachs`
    - alarm: is downloaded automatically and saved in `~/.cache/c2bm/alarm`
    - insurance: download .bif file from https://www.bnlearn.com/bnrepository/discrete-medium.html#insurance and save it in `~/.cache/c2bm/bnlearn_bif_datasets/`
    - hailfinder: download .bif file from https://www.bnlearn.com/bnrepository/discrete-medium.html#insurance and save it in `~/.cache/c2bm/bnlearn_bif_datasets/`
    - celeba: download all required files from https://www.kaggle.com/jessicali9530/celeba-dataset and save them all in `~/.cache/c2bm/CelebA/celeba/`
    - penumothorax: dowload the ResNet50 from https://github.com/Soombit-ai/cxr-clip and place the tar in `~/.cache/c2bm/siim_pneumothorax/pretrained_models/`
                    download the test_png train_png folders from https://www.kaggle.com/datasets/abhishek/siim-png-images and place them in `~/.cache/c2bm/siim_pneumothorax/`
                    move the siim_train.csv from this zip to `~/.cache/c2bm/siim_pneumothorax/`

3) have a look at the configuration files inside the `conf` folder. 
Every configuration file sweep_*.yaml is a sweep configuration used to run experiments on different dataset in sequence. 
A different sweep is available for each model (e.g., c2bm, cem).
A different sweep is available for 2 groups of datasets: synthetic datasets from the bnlearn repository (`sweep_{model_name}_bn.yaml`) and image datasets (`sweep_{model_name}_rw.yaml`).
The configuration files set the parameters to the ones used in the paper.
Comment out the runs you do not want to execute, e.g., less seeds or/and less datasets.

**(NOTE: configuring the sweeper using the `hydra-list-sweeper` package ('grid_params' and 'list_params' notation) prevents from showing possible caught errors during execution. Please use the standard hydra sweeper ('params' notation) for debuggin purposes.)**

4) double-check the other settings inside the configuration file, e.g., number of epochs, etc.

5) CAUSAL DISCOVERY:
   - to discover the graph using the automated pipeline:
        - set `dataset.load_graph: false`. 
        - set the `override causal_discovery: ges` in the configuration defaults. 
        - set the `override llm: gpt` and `override rag: standard` in the configuration defaults. API-keys are required. Place them in the `env.py` file. 
   - to load a learned graph released by the paper authors:
        - copy the `learned_graphs/{dataset_name}/graph.pkl` file to the respective folder in `~/.cache/c2bm/{dataset_name}/`.
        - set `dataset.load_true_graph: false`. 
        - set `load_graph: true`.
   - instead, to load the true graph, if available: 
        - set: `dataset.load_true_graph: true`.
        - set: `dataset.load_graph: false`.

### Local Llama graph refinement with Hugging Face

Using the pip virtual environment, log in interactively (the token is stored outside
the repository):

```bash
.venv/bin/hf auth login
.venv/bin/hf auth whoami
```

Your account must also have access to
[meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct).
Request access on its model page if downloading it returns 403. No token needs to
be added to `env.py`; the loader uses the saved login or `HF_TOKEN`.

For a short Sachs run with GES and local Llama refinement:

```bash
.venv/bin/python main.py --config-name sweep_c2bm_bn \
  hydra.mode=RUN dataset=sachs llm=llama \
  dataset.load_true_graph=false dataset.load_graph=false \
  dataset.autoencoder.epochs=5 trainer.max_epochs=5 trainer.devices=1 \
  engine.test_interv_noise=0
```

The first run downloads Llama weights and the RAG sentence embedding model.
Sachs uses the bundled background documents. Llama inference selects CUDA, Apple
MPS, or CPU according to availability. Generation settings are under
`llm.generation_kwargs`; model loading settings are under `llm.llm_model_kwargs`.
The default Llama configuration does not use 4-bit quantization. Changing from GPT
to Llama is a different experimental setting from the paper's GPT-based results.

6) (optional) to enable logging with wandb, set `trainer.logger: wandb` and insert you wandb entity in env.py:

7) run the code:  `python main.py --config-name sweep_{}.yaml`

8) Visualization of results:
Results will be printed in the terminal. 
The results are saved in the `outputs/` folder, organized by the date and time the sweep started.
To display the results and the intervention plots:
    - set the run paths in `root_result_dir` in `make_plots.py`.
    - execute `python make_plots.py`
    - accuracies will be printed in the terminal and the plots will be saved in the `plots` folder.



## Citation for the original C²BM paper

```
@article{de2025causally,
  title={Causally reliable concept bottleneck models},
  author={De Felice, Giovanni and Flores, Arianna Casanova and De Santis, Francesco and Santini, Silvia and Schneider, Johannes and Barbiero, Pietro and Termine, Alberto},
  journal={arXiv preprint arXiv:2503.04363},
  year={2025}
}
```
