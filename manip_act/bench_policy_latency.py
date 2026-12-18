"""Inference latency of ACT and VLA policies (SmolVLA, pi0, pi0.5) on the robot's computer (Jetson AGX Orin).

Weights are random: latency depends on the architecture, not the values, so no multi-GB checkpoint download.
Inputs are the grasp skill's: front camera 640 x 360, wrist camera 320 x 240, 7-D state, 7-D action; the VLAs also
get a tokenised instruction (dummy tokens, their max length). Times one ``predict_action_chunk`` (one query = one
action chunk) after warm-up, CUDA synchronised.

    python bench_policy_latency.py --policies act smolvla pi0 pi05 --repeats 20 --out bench.json
LeRobot 0.4.4 (the last release for Python 3.10, which the JetPack 6 PyTorch wheels need).
"""
import argparse
import json
import platform
import time

import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

IMAGES = {"observation.images.front": (3, 360, 640), "observation.images.wrist": (3, 240, 320)}


def features():
    inp = {k: PolicyFeature(type=FeatureType.VISUAL, shape=s) for k, s in IMAGES.items()}
    inp[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    return inp, {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,))}


def make(name: str, steps: int, compile_model: bool = False):
    inp, out = features()
    if name == "act":
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        cfg = ACTConfig(input_features=inp, output_features=out, chunk_size=100, n_action_steps=100, device="cuda")
        return ACTPolicy(cfg), 0
    if name == "smolvla":
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        cfg = SmolVLAConfig(input_features=inp, output_features=out, device="cuda", load_vlm_weights=False,
                            num_steps=steps)
        return SmolVLAPolicy(cfg), cfg.tokenizer_max_length
    if name in ("pi0", "pi05"):
        if name == "pi0":
            from lerobot.policies.pi0.configuration_pi0 import PI0Config as C
            from lerobot.policies.pi0.modeling_pi0 import PI0Policy as P
        else:
            from lerobot.policies.pi05.configuration_pi05 import PI05Config as C
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy as P
        cfg = C(input_features=inp, output_features=out, device="cuda", dtype="bfloat16", num_inference_steps=steps,
                compile_model=compile_model, compile_mode="default")
        return P(cfg), cfg.tokenizer_max_length
    raise ValueError(name)


def batch(n_tokens: int):
    b = {k: torch.rand(1, *s, device="cuda") for k, s in IMAGES.items()}
    b[OBS_STATE] = torch.zeros(1, 7, device="cuda")
    if n_tokens:
        b[OBS_LANGUAGE_TOKENS] = torch.randint(0, 1000, (1, n_tokens), device="cuda")
        b[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(1, n_tokens, dtype=torch.bool, device="cuda")
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["act", "smolvla", "pi0", "pi05"])
    ap.add_argument("--steps", type=int, nargs="+", default=[10], help="flow-matching denoising steps (VLAs)")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--bf16", action="store_true", help="ACT / SmolVLA under bf16 autocast (pi0 / pi0.5 are bf16 anyway)")
    ap.add_argument("--compile", action="store_true", help="torch.compile pi0 / pi0.5 (compile time not counted)")
    ap.add_argument("--out", default="bench.json")
    args = ap.parse_args()
    rows = []
    for name in args.policies:
        for steps in (args.steps if name != "act" else [0]):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            policy, n_tok = make(name, steps, args.compile)
            policy = policy.to("cuda").eval()

            build_s = time.time() - t0
            params = sum(p.numel() for p in policy.parameters())
            b = batch(n_tok)
            amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16 and name in ("act", "smolvla"))
            ts = []
            with torch.inference_mode(), amp:
                for i in range((8 if args.compile else 3) + args.repeats):
                    policy.reset()
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    chunk = policy.predict_action_chunk(b)
                    torch.cuda.synchronize()
                    if i >= (8 if args.compile else 3):
                        ts.append((time.perf_counter() - t) * 1000)
            ts.sort()
            row = {"policy": name, "denoise_steps": steps, "bf16": args.bf16 or name.startswith("pi"),
                   "compiled": args.compile and name.startswith("pi"), "params_M": round(params / 1e6, 1),
                   "chunk": list(chunk.shape), "p50_ms": round(ts[len(ts) // 2], 1), "p90_ms": round(ts[int(len(ts) * 0.9)], 1),
                   "min_ms": round(ts[0], 1), "peak_gpu_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   "dtype": str(next(policy.parameters()).dtype), "build_s": round(build_s, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del policy
    json.dump({"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "host": platform.node(),
               "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
