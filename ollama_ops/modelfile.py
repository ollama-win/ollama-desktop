import argparse


def render_modelfile(base: str, num_ctx: int, gpu_layers: int) -> str:
    return (
        f"FROM {base}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER num_gpu {gpu_layers}\n"
        f"PARAMETER temperature 0.2\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a local Ollama Modelfile")
    ap.add_argument("--base", default="qwen4:35b")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--gpu-layers", type=int, default=99)
    args = ap.parse_args()
    print(render_modelfile(args.base, args.ctx, args.gpu_layers))


if __name__ == "__main__":
    main()
