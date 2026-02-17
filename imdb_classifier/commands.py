"""
Main CLI entry point for imdb_classifier commands.

Uses Fire to expose functions as CLI commands.
Since train, export_onnx, and infer use Hydra decorators (@hydra.main),
we wrap them to preserve sys.argv so Hydra can process arguments correctly.
"""

from __future__ import annotations

import sys

import fire


def main():
    """CLI dispatcher using Fire."""

    def train_cmd(*args):
        """Train the model. Pass Hydra overrides as additional arguments."""
        # Preserve original sys.argv
        original_argv = sys.argv[:]
        # Reconstruct sys.argv for Hydra: script_name [overrides...]
        # Don't include the command name - Hydra only expects overrides
        sys.argv = [sys.argv[0]] + list(args)
        # Import here to avoid circular imports and let Hydra process sys.argv
        from imdb_classifier.train import train as train_func

        result = train_func()
        sys.argv = original_argv
        return result

    def export_onnx_cmd(*args):
        """Export model to ONNX. Pass Hydra overrides as additional arguments."""
        original_argv = sys.argv[:]
        # Only include script name and overrides, not command name
        sys.argv = [sys.argv[0]] + list(args)
        from imdb_classifier.export_onnx import export_onnx as export_func

        result = export_func()
        sys.argv = original_argv
        return result

    def infer_cmd(*args):
        """Run inference. Pass Hydra overrides as additional arguments."""
        original_argv = sys.argv[:]
        # Only include script name and overrides, not command name
        sys.argv = [sys.argv[0]] + list(args)
        from imdb_classifier.infer import infer as infer_func

        result = infer_func()
        sys.argv = original_argv
        return result

    fire.Fire(
        {
            "train": train_cmd,
            "export_onnx": export_onnx_cmd,
            "infer": infer_cmd,
        }
    )


if __name__ == "__main__":
    main()
