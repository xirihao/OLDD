# [KDD 2027] Matryoshka Dataset Distillation: You Only Distill Once

This repository provides the DM-based implementation of **One-shot Lossless Dataset Distillation (OLDD)**, jointly optimizing nested synthetic datasets with **1, 10, and 50 images per class (IPC)**.

## Installation

Use Python 3.9-3.12. Install PyTorch and torchvision for your hardware, then install the dependencies. For CUDA 12.8:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

See the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v271) for other builds.

## Datasets

MNIST, FashionMNIST, SVHN, CIFAR10, and CIFAR100 are downloaded automatically to `./data`.

## Usage

Run the following command to jointly optimize and evaluate **IPC 1, 10, and 50**:

```bash
python main.py --dataset CIFAR10 --ipc 50 --data-path ./data --save-path ./outputs
```

Change `--dataset` to use another dataset. Results and generated synthetic data are saved under `./outputs`. Run `python main.py --help` for all options.

## Acknowledgement

Our code is built upon [Dataset Condensation](https://github.com/VICO-UoE/DatasetCondensation). Thanks!

## License

Released under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{shi2027matryoshka,
  title={Matryoshka Dataset Distillation: You Only Distill Once},
  author={Haozhi Shi and Weiying Xie and Yuqi Jia and Xin Zhang and Ruofan Jia and Yunsong Li and Leyuan Fang},
  year={2027},
  booktitle={Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1}
}
```
