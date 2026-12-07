"""Train on a dataset that is not built in.

Any torchvision dataset with the usual ``(root, train, download, transform)``
signature can be registered as it is. Here it is Kuzushiji-MNIST: ten classes
of cursive Japanese characters, the same shape as MNIST.

    uv run python examples/custom_dataset.py --epochs 1
"""

import argparse

from torchvision.datasets import KMNIST

import noisette

noisette.register_dataset("kmnist", KMNIST, channels=1, native_size=28, num_classes=10)

# A dataset that torchvision does not have is a function with the same
# signature. It must apply `transform` to PIL images and return (image, label):
#
# @noisette.register_dataset("my_photos", channels=3, native_size=64)
# def my_photos(root, train, download, transform):
#     return MyPhotoDataset(root, split="train" if train else "val", transform=transform)


def main() -> None:
    """Parse the arguments and run the example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    noisette.train(
        "configs/mnist.toml",
        dataset="kmnist",
        num_epochs=args.epochs,
        ckpt_dir="runs/kmnist/checkpoints",
        out_dir="runs/kmnist/contents",
        log_dir="runs/kmnist",
    )
    pipe = noisette.load("runs/kmnist/checkpoints/best.pt")
    noisette.save_images(pipe.sample(labels=list(range(10)), seed=0), "runs/kmnist/classes.png")


if __name__ == "__main__":
    main()
