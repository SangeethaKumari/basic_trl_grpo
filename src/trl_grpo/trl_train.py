import os
from dotenv import load_dotenv
import torch
import re
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

load_dotenv()

output_dir = os.getenv("OUTPUT_DIR")
logging_dir = os.getenv("LOGGING_DIR")
model_save_path = os.getenv("MODEL_OUT_PATH")


dataset = load_dataset("mlabonne/smoltldr")

model_id = "HuggingFaceTB/SmolLM-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
    attn_implementation="sdpa",
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load LoRA
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
)
model = get_peft_model(model, lora_config)

# Training arguments
training_args = GRPOConfig(
    output_dir=output_dir,
    logging_dir=logging_dir,
    learning_rate=2e-5,
    per_device_train_batch_size=48,
    gradient_accumulation_steps=2,
    max_prompt_length=512,
    max_completion_length=96,
    num_generations=48,
    optim="adamw_8bit",
    num_train_epochs=8,
    bf16=True,
    report_to=["tensorboard"], 
    remove_unused_columns=False,
    logging_steps=1,
)

def reward_len(completions, **kwargs):
    """
    Reward function based on output length similarity to a target length.

    The reward is computed as a normalized score between [0, 1], where 1.0 
    indicates the completion length exactly matches the target length, and 0.0 
    indicates the furthest possible deviation.

    Parameters
    ----------
    completions : list of str
        Generated text completions to evaluate.
    **kwargs : dict
        Additional arguments (not used directly).

    Returns
    -------
    list of float
        Reward scores in the range [0, 1] for each completion.
    """
    
    target_len = 40          # desired token count
    max_len = 96             # should match GRPOConfig.max_completion_length
    out = []
    # Max possible deviation is from the furthest point (either 1 or max_len)
    max_diff = max(abs(target_len - 1), abs(target_len - max_len))
    for c in completions:
        n = len(tokenizer(c, add_special_tokens=False)["input_ids"])
        reward = 1 - (abs(target_len - n) / max_diff)  # normalized to [0, 1]
        out.append(reward)
    return out

def reward_style(completions, **kwargs):
    """
    Reward function for stylistic formatting of completions.

    Penalizes completions containing line breaks. Rewards single-line 
    completions with a score of 1.

    Parameters
    ----------
    completions : list of str
        Generated text completions to evaluate.
    **kwargs : dict
        Additional arguments (not used directly).

    Returns
    -------
    list of int
        Binary reward values (1 for single-line, 0 for multi-line).
    """
    
    out = [0 if "\n" in c else 1 for c in completions]
    return out

_sem_model = None
def _get_sem_model():
    """
    Lazy loader for the semantic similarity model.

    Loads and caches the SentenceTransformer model 
    `all-MiniLM-L6-v2` for semantic encoding.

    Returns
    -------
    SentenceTransformer
        Loaded sentence transformer model for semantic similarity.
    """
    
    global _sem_model
    if _sem_model is None:
        _sem_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sem_model

def reward_sim(completions, **kwargs):
    """
    Reward function based on semantic similarity between prompts and completions.

    Uses a sentence transformer to compute cosine similarity between the 
    Reddit `POST` section in the prompt and the generated TL;DR completion. 
    Scores are normalized to [0, 1].

    Parameters
    ----------
    completions : list of str
        Generated text completions to evaluate.
    **kwargs : dict
        Must include `prompts`, a list of prompt strings containing 'POST:'.

    Returns
    -------
    list of float
        Reward scores in the range [0, 1] for semantic alignment.
    """
    
    sem_model = _get_sem_model()

    # Extract the "POST" section from prompts
    post_re = re.compile(r"POST:\s*(.*?)(?:\n\s*TL;DR:|$)", re.DOTALL)
    prompts = kwargs.get("prompts", [])
    posts = [
        (post_re.search(p).group(1).strip() if post_re.search(p) else p)
        for p in prompts
    ]

    # Handle missing prompts
    if not posts:
        return [0.0] * len(completions)

    # Align posts length with completions length if needed
    if len(posts) == 1 and len(completions) > 1:
        posts = posts * len(completions)
    elif len(posts) != len(completions):
        reps = (len(completions) + len(posts) - 1) // max(1, len(posts))
        posts = (posts * reps)[:len(completions)]

    # Encode & compute cosine similarity
    with torch.no_grad():
        e_gen  = sem_model.encode(completions, convert_to_tensor=True, normalize_embeddings=True)
        e_post = sem_model.encode(posts,       convert_to_tensor=True, normalize_embeddings=True)
        sims = torch.sum(e_gen * e_post, dim=1)  # cosine similarity in [-1, 1]

    # Normalize to [0, 1]
    sims01 = torch.clamp((sims + 1) / 2, 0.0, 1.0)
    out = sims01.cpu().tolist()

    return out

# Trainer
trainer = GRPOTrainer(
    model=model,
    reward_funcs=[reward_len, reward_style, reward_sim],
    args=training_args,
    train_dataset=dataset["train"],
)

trainer.train()

merged_model = trainer.model.merge_and_unload()
merged_model.save_pretrained(model_save_path)
tokenizer.save_pretrained(model_save_path)
