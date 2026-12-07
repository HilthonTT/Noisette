"""Load a checkpoint and draw images from it as tensors.

uv run python examples/sample.py checkpoints/best.pt
"""

import argparse

import noisette


def main() -> None:
    """Parse the arguments and run the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--out", default="contents/example.png")
    args = parser.parse_args()

    pipe = noisette.load(args.checkpoint)
    print(f"{pipe.config.architecture} on {pipe.device}, images of shape {pipe.image_shape}")

    if pipe.num_classes is not None:
        # One row per class, eight of each, from the same eight starting latents.
        labels = [label for label in range(pipe.num_classes) for _ in range(8)]
        images = pipe.sample(labels=labels, sampler="dpmpp", steps=20, guidance=2.0, seed=0)
    else:
        images = pipe.sample(64, sampler="dpmpp", steps=20, seed=0)

    # `images` is an (N, C, H, W) tensor in [0, 1]; do anything with it.
    print(f"mean brightness {images.mean():.3f}")
    noisette.save_images(images, args.out, nrow=8)
    print(f"wrote {args.out}")

    # A walk between two starting latents, holding the class fixed.
    walk = pipe.interpolate(10, seed_start=0, seed_end=1, label=0 if pipe.num_classes else None)
    noisette.save_images(walk, args.out.replace(".png", "_walk.png"), nrow=10)


if __name__ == "__main__":
    main()
