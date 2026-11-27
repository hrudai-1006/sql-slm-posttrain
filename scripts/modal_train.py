"""Modal entrypoint for GPU training."""
import modal

app = modal.App("sql-slm-posttrain")
image = modal.Image.debian_slim().pip_install("torch", "transformers", "trl", "peft", "bitsandbytes", "datasets", "sqlglot", "pyyaml", "unsloth")

@app.function(gpu="A100", image=image, timeout=86400)
def train():
    import os
    import subprocess
    os.chdir("/root/sql-slm-posttrain")
    subprocess.run(["bash", "scripts/run_gpu_train.sh"], check=True)
    subprocess.run(["python", "-m", "src.evals.run_eval", "--config", "configs/eval.yaml"], check=True)

@app.local_entrypoint()
def main():
    train.remote()