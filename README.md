## Navigating with Annealing Guidance Scale in Diffusion Space (SIGGRAPH Asia 2025)

> **Shai Yehezkel\*, Omer Dahary\*, Andrey Voynov, Daniel Cohen-Or**
>
> Denoising diffusion models excel at generating high-quality images conditioned on text prompts, yet their effectiveness heavily relies on careful guidance during the sampling process. Classifier-Free Guidance (CFG) provides a widely used mechanism for steering generation by setting the guidance scale, which balances image quality and prompt alignment. However, the choice of the guidance scale has a critical impact on the convergence toward a visually appealing and prompt-adherent image. In this work, we propose an annealing guidance scheduler which dynamically adjusts the guidance scale over time based on the conditional noisy signal. By learning a scheduling policy, our method addresses the temperamental behavior of CFG. Empirical results demonstrate that our guidance scheduler significantly enhances image quality and alignment with the text prompt, advancing the performance of text-to-image generation. Notably, our novel scheduler requires no additional activations or memory consumption, and can seamlessly replace the common classifier-free guidance, offering an improved trade-off between prompt alignment and quality.

<a href="https://annealing-guidance.github.io/annealing-guidance/"><img src="https://img.shields.io/static/v1?label=Project&message=Website&color=red" height=20.5></a> 
<a href="https://arxiv.org/abs/2506.24108"><img src="https://img.shields.io/badge/arXiv-Annealing-b31b1b.svg" height=20.5></a>

<p align="center">
<img src="assets/2025_annealing.jpg" width="1200px"/>
</p>


We train a guidance scale model that predicts the optimal guidance scale at each denoising step. This model leverages the null prediction for renoising, as illustrated below:

<p align="center">
<img src="assets/alg_ours.jpg" width="800px"/>
</p>


## Environment Setup

Create and activate the conda environment using the provided `environment.yml`:

```sh
conda env create -f environment.yml
conda activate annealing-guidance
```

Alternatively, with [uv](https://docs.astral.sh/uv/) (torch 2.16, diffusers 0.43):

```sh
uv sync --extra train
source .venv/bin/activate
```

---

## Inference

To sample images with the trained annealing scheduler, edit and execute the script:

```sh
python scripts/sample.py
```

## Training

### Preparing the Data

Our training pipeline uses LAION data. To prepare the dataset, run:

```sh
python src/data/laion/download_parquet.py

cd src/data/laion  
bash to_dataset.sh
```


### Running Training

Start training with:

```sh
python scripts/train.py
```
The full training configuration is defined in: `scripts/config.yaml`.

### Training with whole trajectories

`training.objective: traj` trains on sampled trajectories (no images), from a file with one caption per line:

```sh
mkdir -p data && python scripts/coco_captions.py captions_train2017.json > data/captions.txt
python scripts/train.py scripts/config_sd15_traj.yaml   # or scripts/config_sdxl_traj.yaml
```

Set `model_path` in `scripts/sample.py` to the saved checkpoint to sample.


---

## Acknowledgements 
- This code builds on the code from the [diffusers](https://github.com/huggingface/diffusers) library.
- **CFG++** for the renoising (null-prediction) step: https://github.com/CFGpp-diffusion/CFGpp  
- **CADS** for adding noise to the conditioning signal: https://arxiv.org/abs/2310.17347
## Citation
If you use this code for your research, please cite the following work: 
```
@misc{yehezkel2025annealing,
      title={Navigating with Annealing Guidance Scale in Diffusion Space}, 
      author={Shai Yehezkel and Omer Dahary and Andrey Voynov and Daniel Cohen-Or},
      year={2025},
      eprint={2506.24108},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2506.24108}, 
}
```