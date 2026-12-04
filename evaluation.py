"""Report the mean of per-run best-epoch test accuracies for each IPC prefix."""

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from augment import DSA_STRATEGY, DiffAugment, ParamDiffAug
from dm import ipc_levels
from networks import ConvNet


def make_network(info, device, seed=None):
    if seed is None:
        # Preserve the source script's initialization when no seed is supplied.
        torch.random.manual_seed(int(time.time() * 1000) % 100000)
    return ConvNet(info.channel, info.num_classes, info.im_size).to(device)


def select_prefix(images, labels, ipc, k):
    if k not in ipc_levels(ipc):
        raise ValueError("The requested prefix is not available in this synthetic set.")
    selected_images = images.detach().reshape(-1, ipc, *images.shape[1:])[:, :k]
    selected_labels = labels.detach().reshape(-1, ipc)[:, :k]
    return (selected_images.reshape(-1, *images.shape[1:]).clone(),
            selected_labels.reshape(-1).clone())


@torch.no_grad()
def test_accuracy(net, testloader, device):
    net.eval()
    correct, count = 0, 0
    # Iterating a DataLoader consumes a CPU seed even with shuffle=False.
    # Keep measurement passes from changing training augmentation/shuffle seeds.
    with torch.random.fork_rng(devices=[]):
        for batch_images, batch_labels in testloader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            prediction = net(batch_images).argmax(dim=1)
            correct += (prediction == batch_labels).sum().item()
            count += batch_labels.numel()
    if count == 0:
        raise ValueError("The evaluation dataset is empty.")
    return correct / count


def evaluate_once(images, labels, info, testloader, args):
    net = make_network(info, args.device, args.seed)
    trainloader = DataLoader(TensorDataset(images, labels),
                             batch_size=args.batch_train, shuffle=True, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    learning_rate = args.lr_net
    optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate,
                                momentum=0.9, weight_decay=0.0005)
    aug_param = ParamDiffAug()
    started = time.perf_counter()
    best_accuracy, best_epoch = -1.0, None
    test_accuracies = []
    # Retain the original inclusive epoch loop and optimizer reset schedule.
    for epoch in range(args.epoch_eval_train + 1):
        net.train()
        for batch_images, batch_labels in trainloader:
            batch_images = DiffAugment(batch_images.to(args.device),
                                       DSA_STRATEGY, param=aug_param)
            batch_labels = batch_labels.to(args.device)
            loss = criterion(net(batch_images), batch_labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        accuracy = test_accuracy(net, testloader, args.device)
        test_accuracies.append(accuracy)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch

        if epoch == args.epoch_eval_train // 2 + 1:
            learning_rate *= 0.1
            optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate,
                                        momentum=0.9, weight_decay=0.0005)

    return {
        "best_accuracy": best_accuracy,
        "best_epoch": best_epoch,
        "last_accuracy": test_accuracies[-1],
        "test_accuracies": test_accuracies,
        "time_seconds": time.perf_counter() - started,
    }


def evaluate_prefixes(images, labels, info, testloader, args):
    results = {}
    for k in ipc_levels(args.ipc):
        prefix_images, prefix_labels = select_prefix(images, labels, args.ipc, k)
        accuracies, runs = [], []
        for repeat in range(args.num_eval):
            run = evaluate_once(prefix_images, prefix_labels, info, testloader, args)
            run["repeat"] = repeat + 1
            runs.append(run)
            accuracies.append(run["best_accuracy"])
            print(f"  IPC={k:2d} eval={repeat + 1}/{args.num_eval} "
                  f"best_test_accuracy={100 * run['best_accuracy']:.2f}% "
                  f"best_epoch={run['best_epoch']} time={run['time_seconds']:.1f}s", flush=True)
        results[k] = {
            "selection": "best_test_epoch_per_network",
            "accuracies": accuracies,
            "mean": float(np.mean(accuracies)),
            "std": float(np.std(accuracies)),
            "runs": runs,
        }
        print(f"  IPC={k:2d} mean={100 * results[k]['mean']:.2f}% "
              f"std={100 * results[k]['std']:.2f}%", flush=True)
    return results
