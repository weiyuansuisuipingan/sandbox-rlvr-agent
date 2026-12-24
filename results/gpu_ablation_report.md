# Sandbox-RLVR Dual-GPU (2x RTX 4090D) Real Qwen2.5-Coder Ablation Report

Real GPU post-training comparison of **Base**, **GRPO**, **DAPO**, **GSPO**, and **OPD** (Student: `Qwen2.5-Coder-1.5B-Instruct`, OPD Teacher: `Qwen2.5-Coder-7B-Instruct`) on 20 executable Python Coding & SQLite SQL tasks in isolated `LocalSandbox`.

| Run | Pass@1 (All 20) | Coding Pass@1 | SQL Pass@1 | Mean Reward | Eval Avg Tokens | Zero-Var Ratio | Mean KL | Elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE** | **5.0%** (1/20) | 0.0% | 10.0% | 0.229 | 235.8 | - | - | - |
| **GRPO** | **5.0%** (1/20) | 0.0% | 10.0% | 0.241 | 243.2 | 28.1% | 0.0000 | 542.9 |
| **DAPO** | **5.0%** (1/20) | 0.0% | 10.0% | 0.234 | 236.8 | 6.2% | 0.0001 | 521.7 |
| **GSPO** | **5.0%** (1/20) | 0.0% | 10.0% | 0.215 | 242.1 | 15.6% | 0.0000 | 535.0 |
| **OPD** | **5.0%** (1/20) | 0.0% | 10.0% | 0.240 | 233.1 | 18.8% | 0.1301 | 539.0 |
