# SHformer Evaluation Code

This repository contains the evaluation script for *SHformer: A Physics-Informed Hierarchical Federated Framework for Secure Carbon Estimation in Industrial Cyber-Physical Systems*.

## Run on GitHub

[**Request Evaluation**](https://github.com/JZHsiu/SHformer-review/issues/new?title=Request%20evaluation&body=Run%20the%20full%20archived%20evaluation.) · [View Actions runs](https://github.com/JZHsiu/SHformer-review/actions/workflows/reviewer-evaluation.yml)

1. Sign in to GitHub, open **Request Evaluation** and click **Create**. Keep the prefilled title unchanged. Your GitHub username and request will be public. Do not include personal details or confidential review comments.
2. In **Actions**, open **Evaluation request** with the matching issue number.
3. Read the summary tables and download **review-results** under **Artifacts** for the PNG figures and CSV tables.

The workflow requests a full evaluation from a restricted service. The dataset remains private.

## Evaluation scope

- Figures 8–12 and 14, and Supplementary Figures S1–S2
- Tables II–IV and Supplementary Tables SIII–SIV

The script reads archived simulation data and prediction traces, applies the recorded evaluation settings, and recomputes the metrics. The evaluation workbook documents the origin and evaluation procedure for each result, including retrospective calibration where applicable. Figure 11 reproduces archived single-GPU timings and estimated communication volumes. The deployment scenarios for Parks C and D are virtual.

## Run with authorized data access

Use Python 3.12. The evaluation data archive is held separately under restricted access. In an authorized environment, run the full evaluation or select a single experiment.

```bash
python -m pip install numpy==2.5.5 matplotlib==3.10.9
python 测试.py --data /path/to/测试数据.zip
python 测试.py --data /path/to/测试数据.zip --suite figure8
```
