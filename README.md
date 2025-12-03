# Reddit Summarization with GRPO and LoRA

This project fine-tunes **[HuggingFaceTB/SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct)**, a small instruction-tuned language model, to generate TL;DR summaries of Reddit posts.  
Training is performed using **Group Relative Policy Optimization (GRPO)** with custom reward functions, and optimized with **LoRA (Low-Rank Adaptation)** for efficient fine-tuning.  

---

##  Features
- Uses the [mlabonne/smoltldr](https://huggingface.co/datasets/mlabonne/smoltldr) dataset of Reddit posts and TL;DR summaries.
- Implements **custom reward functions**:
  - **Length-based reward** (`reward_len`) – encourages outputs close to a target length.
  - **Style-based reward** (`reward_style`) – rewards single-line summaries, penalizes multi-line.
  - **Semantic similarity reward** (`reward_sim`) – ensures generated TL;DRs are semantically aligned with the original Reddit post.
- Fine-tunes with **LoRA adapters** for parameter-efficient training.
- Integrated with **TensorBoard** for logging and visualization.
- Produces a merged fine-tuned model ready for inference.

---

##  Setup

1. **Unpack and open** the project in your preferred code editor.  
2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Configure environment variables** in a `.env` file:

   ```env
   OUTPUT_DIR=./output
   LOGGING_DIR=./logs
   MODEL_OUT_PATH=./trained_model
   ```

---

##  Running

### Training

Run the training loop with:

```bash
uv run src/trl_grpo/trl_train.py
```

### Evaluate Trained Model

Open the notebook:

```bash
load_trained.ipynb
```

### Save Model Checkpoints

Checkpoint saving workflow:

```bash
save_checkpoint.ipynb
```

---

##  Monitoring

Track training progress with TensorBoard:

```bash
tensorboard --logdir=./logs
```

---

##  Outputs

* Fine-tuned **SmolLM-135M-Instruct** model saved at `MODEL_OUT_PATH`
* Tokenizer saved alongside the model for evaluation and inference
* Training logs stored in `LOGGING_DIR`
