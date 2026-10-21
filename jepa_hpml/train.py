"""Run upstream ``finetune.py`` unmodified, with measurement callbacks injected.

Usage:
    python -m jepa_hpml.train [wrapper options] -- [finetune.py options]

Example (time 8 steps of LLM-JEPA, no checkpoints, no final save):
    python -m jepa_hpml.train --timing-out results/timing/jepa.json \
        --max-steps 8 --no-save --exit-after-train -- \
        --train_file upstream/datasets/synth_train.jsonl --output_dir /tmp/ft \
        --last_token -2 --lbd 1.0 --predictors 1

Works under torchrun as well; ``finetune.py`` handles the distributed setup.
"""

import argparse
import sys

import transformers

from .callbacks import StepTimerCallback
from .env import collect_run_info
from .upstream import import_upstream


def parse_args(argv):
    if "--" in argv:
        split = argv.index("--")
        own, upstream_argv = argv[:split], argv[split + 1 :]
    else:
        own, upstream_argv = [], argv
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--timing-out", help="Write per-step timing JSON here.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=2,
        help="Leading steps excluded from the timing mean.",
    )
    parser.add_argument(
        "--max-steps", type=int, help="Stop after this many optimizer steps."
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Suppress checkpoint saves."
    )
    parser.add_argument(
        "--exit-after-train",
        action="store_true",
        help="Exit once training ends, skipping finetune.py's final model save.",
    )
    parser.add_argument(
        "--force-right-padding",
        action="store_true",
        help="Override the tokenizer's padding side. Needed for mirrors such as "
        "unsloth/Llama-3.2-1B-Instruct, which pad on the left; the official "
        "tokenizer and --additive_mask expect right padding.",
    )
    return parser.parse_args(own), upstream_argv


def install_hooks(callbacks, force_right_padding=False):
    """Patch transformers so upstream's Trainer and tokenizer pick up our changes."""
    orig_trainer_init = transformers.Trainer.__init__

    def trainer_init(self, *args, **kwargs):
        kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + callbacks
        orig_trainer_init(self, *args, **kwargs)

    transformers.Trainer.__init__ = trainer_init

    if force_right_padding:
        orig_from_pretrained = transformers.AutoTokenizer.from_pretrained

        def from_pretrained(*args, **kwargs):
            tokenizer = orig_from_pretrained(*args, **kwargs)
            tokenizer.padding_side = "right"
            return tokenizer

        transformers.AutoTokenizer.from_pretrained = staticmethod(from_pretrained)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args, upstream_argv = parse_args(argv)

    callbacks = []
    if args.timing_out or args.max_steps is not None or args.no_save:
        callbacks.append(
            StepTimerCallback(
                output_file=args.timing_out or "step_timing.json",
                warmup_steps=args.warmup_steps,
                max_steps=args.max_steps,
                disable_saving=args.no_save,
                exit_on_end=args.exit_after_train,
                run_info=collect_run_info(["jepa_hpml.train", *argv]),
            )
        )
    install_hooks(callbacks, force_right_padding=args.force_right_padding)

    finetune = import_upstream("finetune")
    sys.argv = ["finetune.py", *upstream_argv]
    finetune.main()


if __name__ == "__main__":
    main()
