"""Main DM experiment: one nested synthetic set with IPC levels 1, 10 and 50."""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import uuid

import numpy as np
import torch
from torch.utils.data import DataLoader

from augment import ParamDiffAug
from data import DATASETS, cache_real_images, load_datasets
from dm import IPC_LEVELS, distill_step, ipc_levels
from evaluation import evaluate_prefixes, make_network, select_prefix


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="CIFAR10")
    parser.add_argument("--ipc", type=int, choices=IPC_LEVELS, default=50,
                        help="Maximum images per class; all available 1/10/50 prefixes are optimized.")
    parser.add_argument("--iterations", "--Iteration", type=positive_int, default=20000,
                        help="Number of image optimizer steps.")
    parser.add_argument("--eval-interval", type=positive_int, default=2000)
    parser.add_argument("--num-exp", "--num_exp", type=positive_int, default=1)
    parser.add_argument("--num-eval", "--num_eval", type=positive_int, default=1,
                        help="Evaluation networks per IPC prefix (default: 1).")
    parser.add_argument("--epoch-eval-train", "--epoch_eval_train", type=int, default=1000,
                        help="Inclusive final evaluation-training epoch (0..N); test each epoch and retain the best accuracy.")
    parser.add_argument("--lr-img", "--lr_img", type=positive_float, default=1.0)
    parser.add_argument("--lr-net", "--lr_net", type=positive_float, default=0.01)
    parser.add_argument("--batch-real", "--batch_real", type=positive_int, default=256)
    parser.add_argument("--batch-train", "--batch_train", type=positive_int, default=256)
    parser.add_argument("--img-rho", "--img_rho", type=positive_float, default=10.0)
    parser.add_argument("--data-path", "--data_path", default="data")
    parser.add_argument("--save-path", "--save_path", default="outputs")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional seed. With no seed, retain time-based network/augmentation seeds.")
    parser.add_argument("--download-only", action="store_true",
                        help="Download/check dataset files, then exit without training.")
    args = parser.parse_args(argv)
    if args.epoch_eval_train < 0:
        parser.error("--epoch-eval-train must be nonnegative")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - args.num_exp:
        parser.error("--seed and subsequent experiment seeds must fit in an unsigned 32-bit integer")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu, cuda or cuda:N.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch or use --device cpu.")
    return str(device)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def save_synthetic_checkpoint(path, images, labels, info, args, step, ipc,
                              accuracies, checkpoint_selection):
    torch.save({
        "images": images.detach().cpu(),
        "labels": labels.detach().cpu(),
        "dataset": args.dataset,
        "dataset_info": asdict(info),
        "ipc": ipc,
        "source_ipc": args.ipc,
        "levels": list(ipc_levels(ipc)),
        "step": step,
        "seed": args.seed,
        "evaluation_selection": args.evaluation_selection,
        "checkpoint_selection": checkpoint_selection,
        "accuracies": accuracies,
    }, path)


def summarize_accuracies(accuracies):
    return {"accuracies": accuracies, "mean": float(np.mean(accuracies)),
            "std": float(np.std(accuracies))}


def main(argv=None):
    args = parse_args(argv)
    info, train_dataset, test_dataset = load_datasets(args.dataset, args.data_path)
    if args.download_only:
        print(f"{args.dataset}: {len(train_dataset)} training images, "
              f"{len(test_dataset)} evaluation images. Data ready at {Path(args.data_path).resolve()}")
        return

    args.device = resolve_device(args.device)
    args.evaluation_selection = "best_test_epoch_per_network"
    args.checkpoint_selection = "best_mean_per_ipc_across_distillation_steps"
    levels = ipc_levels(args.ipc)
    run_name = (f"{args.dataset}_ipc{args.ipc}_"
                f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}")
    run_dir = Path(args.save_path).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "config.json", vars(args))
    print(f"Device: {args.device}; IPC levels: {levels}; output: {run_dir.resolve()}", flush=True)
    print("Caching normalized real images on the training device...", flush=True)
    real_images, class_indices = cache_real_images(train_dataset, info, args.device)
    del train_dataset
    if any(len(indices) < args.ipc for indices in class_indices):
        raise ValueError("Every class must have at least ipc real images for initialization.")
    testloader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    def sample_real(class_index, count):
        indices = np.random.permutation(class_indices[class_index])[:count]
        return real_images[indices]

    evaluations = []
    best_by_experiment = []
    final_accuracies = {k: [] for k in levels}
    last_accuracies = {k: [] for k in levels}
    base_seed = args.seed
    for experiment in range(args.num_exp):
        args.seed = None if base_seed is None else base_seed + experiment
        if args.seed is not None:
            set_seed(args.seed)
        print(f"Experiment {experiment + 1}/{args.num_exp}", flush=True)
        image_syn = torch.randn((info.num_classes * args.ipc, info.channel, *info.im_size),
                                dtype=torch.float32, device=args.device, requires_grad=True)
        label_syn = torch.arange(info.num_classes, device=args.device).repeat_interleave(args.ipc)
        with torch.no_grad():
            for class_index in range(info.num_classes):
                image_syn[class_index * args.ipc:(class_index + 1) * args.ipc].copy_(
                    sample_real(class_index, args.ipc))
        optimizer = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
        previous = {k: None for k in levels}
        aug_param = ParamDiffAug()
        best_results = {}
        best_by_experiment.append({"experiment": experiment, "seed": args.seed,
                                   "ipc_results": best_results})

        for step in range(1, args.iterations + 1):
            net = make_network(info, args.device, args.seed)
            previous, weights, ratios, loss = distill_step(
                image_syn, sample_real, net, optimizer, args, previous, aug_param)
            del net
            if step == 1 or step % 100 == 0 or step == args.iterations:
                detail = " ".join(f"IPC{k}:w={weights[k]:.4f},r={ratios[k]:.4f}" for k in levels)
                print(f"Step {step}/{args.iterations} loss={loss:.6f} {detail}", flush=True)

            if step % args.eval_interval == 0 or step == args.iterations:
                print(f"Evaluation after {step} image updates", flush=True)
                results = evaluate_prefixes(image_syn, label_syn, info, testloader, args)
                evaluations.append({"experiment": experiment, "step": step,
                                    "seed": args.seed, "ipc_results": results})
                for k in levels:
                    if k not in best_results or results[k]["mean"] > best_results[k]["result"]["mean"]:
                        prefix_images, prefix_labels = select_prefix(image_syn, label_syn, args.ipc, k)
                        checkpoint_name = f"best_ipc{k}_exp{experiment}.pt"
                        prefix_results = {level: results[level] for level in ipc_levels(k)}
                        save_synthetic_checkpoint(
                            run_dir / checkpoint_name, prefix_images, prefix_labels,
                            info, args, step, k, prefix_results, args.checkpoint_selection)
                        best_results[k] = {"step": step, "checkpoint": checkpoint_name,
                                           "result": results[k]}
                        print(f"New best IPC={k}: step={step} "
                              f"accuracy={100 * results[k]['mean']:.2f}%", flush=True)
                save_json(run_dir / "metrics.json", {"evaluations": evaluations,
                                                     "best_by_experiment": best_by_experiment})
                if step == args.iterations:
                    for k in levels:
                        last_accuracies[k].extend(results[k]["accuracies"])
                    save_synthetic_checkpoint(
                        run_dir / f"synthetic_exp{experiment}.pt", image_syn, label_syn,
                        info, args, step, args.ipc, results, "last_distillation_step")

        for k in levels:
            final_accuracies[k].extend(best_results[k]["result"]["accuracies"])

    summary, last_summary = {}, {}
    for k, accuracies in final_accuracies.items():
        summary[k] = {"selection": args.evaluation_selection,
                      "checkpoint_selection": args.checkpoint_selection,
                      **summarize_accuracies(accuracies),
                      "checkpoints": [
                          {"experiment": entry["experiment"],
                           "step": entry["ipc_results"][k]["step"],
                           "file": entry["ipc_results"][k]["checkpoint"]}
                          for entry in best_by_experiment
                      ]}
        last_summary[k] = {"selection": args.evaluation_selection,
                           "checkpoint_selection": "last_distillation_step",
                           **summarize_accuracies(last_accuracies[k])}
        selected_steps = [item["step"] for item in summary[k]["checkpoints"]]
        print(f"Best IPC={k}: n={len(accuracies)} steps={selected_steps} "
              f"mean={100 * summary[k]['mean']:.2f}% std={100 * summary[k]['std']:.2f}%", flush=True)
    save_json(run_dir / "metrics.json", {"evaluations": evaluations,
                                         "best_by_experiment": best_by_experiment,
                                         "final": summary, "last": last_summary})
    print(f"Saved to {run_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
