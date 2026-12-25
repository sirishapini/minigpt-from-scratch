"""Command-line interface: ``minigpt demo|train|generate``."""

from __future__ import annotations

import argparse
import sys

from .model import GPT
from .train import BUILTIN_CORPUS, generate, train


def _add_model_args(parser):
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)


def _config_kwargs(args):
    return {
        "block_size": args.block_size,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_embd": args.n_embd,
    }


def _demo(args) -> int:
    print("Training a tiny GPT on the built-in corpus (NumPy only)...")
    model, tokenizer, losses = train(
        BUILTIN_CORPUS,
        steps=args.steps,
        seed=args.seed,
        config_kwargs=_config_kwargs(args),
    )
    print(f"parameters: {model.num_params():,}")
    print(f"vocab size: {tokenizer.vocab_size} characters")
    print(f"loss: {losses[0]:.4f} (step 0) -> {losses[-1]:.4f} (step {len(losses) - 1})")
    text = generate(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(f"\ngenerated (prompt={args.prompt!r}):\n{text}")
    return 0


def _train(args) -> int:
    if args.input:
        with open(args.input, encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = BUILTIN_CORPUS
    model, tokenizer, losses = train(
        text,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        config_kwargs=_config_kwargs(args),
    )
    print(f"parameters: {model.num_params():,}")
    print(f"loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    if args.out:
        model.save(args.out, tokenizer)
        print(f"checkpoint saved to {args.out}")
    return 0


def _generate(args) -> int:
    if args.checkpoint:
        model, tokenizer = GPT.load(args.checkpoint)
    else:
        print(
            "no --checkpoint given; training a quick demo model first",
            file=sys.stderr,
        )
        model, tokenizer, _ = train(
            BUILTIN_CORPUS,
            steps=args.steps,
            seed=args.seed,
            config_kwargs=_config_kwargs(args),
            verbose=False,
        )
    print(
        generate(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="minigpt", description="Tiny GPT from scratch in pure NumPy."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="train on the built-in corpus and generate")
    demo.add_argument("--steps", type=int, default=300)
    demo.add_argument("--prompt", default="the cat")
    demo.add_argument("--max-new-tokens", type=int, default=120)
    demo.add_argument("--temperature", type=float, default=0.8)
    demo.add_argument("--top-k", type=int, default=10)
    _add_model_args(demo)
    demo.set_defaults(func=_demo)

    train_parser = sub.add_parser("train", help="train on a text file")
    train_parser.add_argument("--input", help="UTF-8 text file (default: built-in corpus)")
    train_parser.add_argument("--out", help="checkpoint .npz path to save")
    train_parser.add_argument("--steps", type=int, default=500)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--lr", type=float, default=3e-3)
    _add_model_args(train_parser)
    train_parser.set_defaults(func=_train)

    gen = sub.add_parser("generate", help="generate text from a checkpoint")
    gen.add_argument("--checkpoint", help="checkpoint .npz from `minigpt train`")
    gen.add_argument("--prompt", default="the cat")
    gen.add_argument("--max-new-tokens", type=int, default=120)
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--top-k", type=int, default=10)
    gen.add_argument("--steps", type=int, default=200,
                     help="demo training steps when no checkpoint is given")
    _add_model_args(gen)
    gen.set_defaults(func=_generate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
