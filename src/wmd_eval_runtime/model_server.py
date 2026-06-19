from __future__ import annotations

import argparse
from pathlib import Path


def _load_policy(args: argparse.Namespace):
    import transformers.modeling_utils as mu
    import torch

    mu.str_to_torch_dtype.setdefault("C64", torch.complex64)

    from world_multidreamer.data.embodiment_tags import EmbodimentTag
    from world_multidreamer.runtime.policy.sim_policy_adapter import SimulationPolicyWrapper
    from world_multidreamer.runtime.policy.world_multidreamer_policy import WorldMultiDreamerPolicy

    device = int(args.device) if str(args.device).isdigit() else args.device

    try:
        embodiment_tag = EmbodimentTag(args.embodiment_tag)
    except ValueError:
        embodiment_tag = EmbodimentTag[args.embodiment_tag]
    policy = WorldMultiDreamerPolicy(
        embodiment_tag=embodiment_tag,
        model_path=args.model_path,
        device=device,
        strict=not args.no_strict,
        sample_timestep_from_beta_dist=args.sample_timestep_from_beta_dist,
        denoising_timesteps=args.denoising_timesteps,
        verbose=args.verbose,
    )
    if args.sim_policy_wrapper:
        policy = SimulationPolicyWrapper(policy, strict=not args.no_strict)
    return policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--embodiment-tag", default="general_embodiment")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--sim-policy-wrapper", action="store_true", default=True)
    parser.add_argument("--no-sim-policy-wrapper", dest="sim_policy_wrapper", action="store_false")
    parser.add_argument("--no-strict", action="store_true")
    parser.add_argument("--sample-timestep-from-beta-dist", action="store_true")
    parser.add_argument("--denoising-timesteps", type=float, nargs="*", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.model_path.startswith("/") and not Path(args.model_path).exists():
        raise FileNotFoundError(f"model path does not exist: {args.model_path}")

    print("Starting WorldMultiDreamer RoboCasa365 policy server")
    print(f"  model_path: {args.model_path}")
    print(f"  device: {args.device}")
    print(f"  bind: {args.host}:{args.port}")
    policy = _load_policy(args)
    from wmd_eval_runtime.transport import PolicyServer

    PolicyServer(policy=policy, host=args.host, port=args.port).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
