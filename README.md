# Small-World K-Connected Neural Networks (`k=1, 2` Handshake Topology)

An empirical study on **ultra-sparse neural topologies** inspired by the "Six Degrees of Separation" (Small-World / Expander Graphs), replacing dense fully connected layers with fixed-degree sparse connectivity ($k \in \{1, 2\}$ connections per neuron) and asymmetric split-connectivity architectures.

## Core Mechanism

In standard dense `MLP` layers, each neuron connects to all $N$ inputs, leading to severe overfitting on discrete symbolic rules and massive parameter bloat on high-dimensional inputs. We enforce a fixed in-degree $k$ per neuron using cyclic column alignment ($k=1$) plus random small-world handshakes ($k-1$ long-range links), paired with variance-preserving scaling $\sqrt{N / k}$.

## Benchmark Results (3 Random Seeds)

### 1. Compositional Symbolic Logic (`FULL SCAN`)

| Architecture | Active Weights | Test Accuracy (Mean ± Std) | Parameter Efficiency (`Acc / Active Weights × 100`) |
| :--- | :---: | :---: | :---: |
| Standard Dense MLP (Full $k$) | `4,864` | `37.72% ± 9.82%` | `0.78` |
| **Pure Column-Sparse Net (`k=1`)** | **`896`** | **`50.39% ± 1.47%`** | **`5.62` (7.2× higher)** |
| **Pure 2-Handshake Net (`k=2`)** | **`1,024`** | **`50.39% ± 1.47%`** | **`4.92` (6.3× higher)** |
| Direct Split Net (`50% k=1 + 50% k=2`) | `960` | `46.11% ± 7.51%` | `4.80` |
| Direct Split Net (`50% Full + 50% k=1`) | `2,880` | `37.11% ± 10.88%` | `1.29` |

### 2. High-Dimensional Spatial Pathfinding (`Maze 15×15` — 450 Inputs)

| Architecture | Active Weights | Test Accuracy (Mean ± Std) | Compression Ratio |
| :--- | :---: | :---: | :---: |
| Standard Dense MLP (Full $k$) | `48,192` | `46.83% ± 1.98%` | `1.0×` |
| Pure Column-Sparse Net (`k=1`) | `576` | `38.25% ± 0.89%` | **`83.7×` smaller** |
| Pure 2-Handshake Net (`k=2`) | `768` | `39.33% ± 0.66%` | **`62.8×` smaller** |
| **Direct Split Net (`50% k=1 + 50% k=2`)** | **`672`** | **`40.08% ± 0.92%`** | **`71.7×` smaller** |
| Direct Split Net (`50% Full + 50% k=1`) | `24,384` | `45.50% ± 0.71%` | `2.0×` smaller |

## Key Findings
* **Sparsity Prevents Symbolic Overfitting:** Restricting neurons to $k=1$ or $k=2$ connections boosts `FULL SCAN` accuracy by **`+12.67%`** over dense `MLP` (`50.39%` vs. `37.72%`) while cutting active weights by **81.6%** and reducing cross-seed variance **6.7×**.
* **Extreme Edge-AI Compression:** On 450-dimensional spatial mazes, a split `k=1 / k=2` network retains strong pathfinding performance (`40.08%`) using only **672 active parameters** (**71.7× compression**).

## Quick Start

```bash
pip install -r requirements.txt
python small_world_benchmark.py
```
