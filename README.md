# SHformer Evaluation Code

This repository contains the evaluation script for *SHformer: A Physics-Informed
Hierarchical Federated Framework for Secure Carbon Estimation in Industrial
Cyber-Physical Systems*.

## Evaluation scope

- Figures 8–12 and 14, and Supplementary Figures S1–S2
- Tables II–IV and Supplementary Tables SIII–SIV

The script reads archived simulation data and prediction traces, applies the
recorded evaluation settings, and recomputes the metrics. The outputs include
an Excel workbook, PNG figures, and a Markdown report. The workbook documents
the origin and evaluation procedure for each result, including retrospective
calibration where applicable.

## Running with authorized access to the data

Use Python 3.12. The evaluation data archive is held separately under restricted
access. An authorized environment can run the entire evaluation or one experiment:

```bash
python -m pip install numpy==2.5.5 matplotlib==3.10.9
python 测试.py --data /path/to/测试数据.zip
python 测试.py --data /path/to/测试数据.zip --suite figure8
```

Figure 11 reproduces archived single-GPU timings and estimated communication
volumes. The deployment scenarios for Parks C and D are virtual.

## Browser-based evaluation

The restricted online evaluation service is pending deployment. The review
link will be added here once that service is available.
