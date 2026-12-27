"""usage: train.py <base folder> <output folder> [epochs]"""
import sys
from laya.train import TrainConfig, finetune
r = finetune("train.jsonl", sys.argv[1], sys.argv[2], TrainConfig(epochs=int((sys.argv[3:] or [2])[0]), label_smoothing=0.05, micro_batch=32, grad_accum=2, encoder_lr=2.5e-5, eval_data="val.jsonl", shuffle_options=("choice",), max_len=1024, head_max_len=256, gradient_checkpointing=False, log_every=25))
print({k: v for k, v in r.items() if isinstance(v, (int, float, str, dict))})
