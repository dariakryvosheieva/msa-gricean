# Model Synthesis Architecture for Pragmatic Implicatures

Final project for MIT 9.66 (Computational Cognitive Science). Applies the **Model Synthesis Architecture** (MSA; [Wong et al., 2025](https://arxiv.org/abs/2507.12547)) to pragmatic implicatures governed by the **Gricean maxims** ([Grice, 1989](https://courses.media.mit.edu/2004spring/mas966/Grice%20Logic%20and%20Conversation.pdf)).

For each of the four maxims—Quantity, Quality, Relevance, and Clarity—we construct four items (short scenes) in MSA's *background-observation-question* format. We then compare how the MSA model's inferences based on the maxims match human participants.

## Running the Experiments

### 0. Clone the repo

```bash
git clone https://github.com/dariakryvosheieva/msa-gricean.git
cd msa-gricean
```

### 1. Set up a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt   # Python packages
bash scripts/install_webppl.sh    # Node and WebPPL
```

### 3. Run MSA

#### A local model on a GPU:

```bash
sbatch --export=ALL \
  -p mit_normal_gpu \
  --gres=gpu:h100:2 \
  --mem=192G \
  -t 06:00:00 \
  scripts/run_msa.sh
```

* The default model is `Qwen/Qwen3-Coder-Next-FP8`; you can set the environment variable `MSA_MODEL` to override it.

* If the job times out, resubmitting will skip completed items.

#### An API model:

```bash
export OPENAI_API_KEY="$(cat ~/.config/openai/api_key)"

python -m msa run \
  --backend openai \
  --model gpt-6.2-sol
```

* Ensure you have an OpenAI API key saved in `~/.config/openai/api_key`.

### 4. Run the model directly on the items

This runs the model in a simpler setting as a control (the prompt is just a short instruction followed by the item; no WebPPL).

#### A local model on a GPU:

```bash
sbatch --export=ALL \
  -p mit_normal_gpu \
  --gres=gpu:h100:2 \
  --mem=192G \
  -t 06:00:00 \
  scripts/run_direct.sh
```

#### An API model:

```bash
export OPENAI_API_KEY="$(cat ~/.config/openai/api_key)"

python -m msa direct \
  --backend openai \
  --model gpt-6.2-sol
```

### 5. Score agreement with human subjects

```bash
python -m msa score-humans \
  --responses results/responses.csv \
  --results results/gpt-6.2-sol
```

* `results/responses.csv` stores responses from 50 human subjects.

### 6. Run statistical tests to compare scores

```bash
python -m msa compare \
  --responses results/responses.csv \
  --model-a Qwen/Qwen3-Coder-Next-FP8 \
  --model-b gpt-6.2-sol
```

* Contrasts are MSA minus direct, and `--model-a` minus `--model-b`.
