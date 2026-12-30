import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'=== SMALL-WORLD K-CONNECTED & SPLIT NETS BENCHMARK | {device} ===')

class KConnectedLinear(nn.Module):
    """Linear layer with fixed in-degree k per neuron (Small-World / Column-Sparse topology)."""
    def __init__(self, in_features: int, out_features: int, k: int, seed: int = 42):
        super().__init__()
        self.in_features = in_features
        self.k = min(k, in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')

        rng = np.random.RandomState(seed)
        mask = torch.zeros(out_features, in_features)
        for out_i in range(out_features):
            if self.k == in_features:
                mask[out_i, :] = 1.0
            elif self.k == 1:
                mask[out_i, out_i % in_features] = 1.0
            else:
                local_idx = out_i % in_features
                others = [idx for idx in range(in_features) if idx != local_idx]
                chosen = rng.choice(others, size=self.k - 1, replace=False)
                mask[out_i, local_idx] = 1.0
                mask[out_i, chosen] = 1.0
        self.register_buffer('mask', mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = np.sqrt(self.in_features / max(1, self.k))
        return F.linear(x, self.weight * self.mask * scale, self.bias)

class DirectSplitSmallWorldNet(nn.Module):
    """Asymmetric split-connectivity network: 50% neurons with degree k1, 50% with degree k2."""
    def __init__(self, in_dim: int, out_dim: int, hid: int = 64, k1: int = 1, k2: int = 2, seed: int = 42):
        super().__init__()
        half = hid // 2
        self.b1_l1 = KConnectedLinear(in_dim, half, k=k1, seed=seed)
        self.b1_l2 = KConnectedLinear(half, half, k=k1, seed=seed + 10)
        self.b2_l1 = KConnectedLinear(in_dim, half, k=k2, seed=seed + 20)
        self.b2_l2 = KConnectedLinear(half, half, k=k2, seed=seed + 30)
        self.head = nn.Linear(hid, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z1 = F.gelu(self.b1_l2(F.gelu(self.b1_l1(x))))
        z2 = F.gelu(self.b2_l2(F.gelu(self.b2_l1(x))))
        return self.head(torch.cat([z1, z2], dim=-1))

def make_scan_data(n_train: int = 2400, n_test: int = 600, seed: int = 42):
    rng = np.random.RandomState(seed)

    def gen(is_test):
        if is_test:
            a, t, m, c = 2, rng.randint(3, 5), rng.randint(1, 3), rng.randint(0, 2)
        else:
            if rng.rand() < 0.75:
                a, t, m, c = rng.randint(0, 2), rng.randint(3, 5), rng.randint(0, 3), rng.randint(0, 2)
            else:
                a, t, m, c = 2, rng.randint(3, 5), 0, 0
        toks = [a, t, 5 + m if m > 0 else 0, 7 if c else 0]
        v = np.zeros(32, dtype=np.float32)
        for i, tk in enumerate(toks):
            v[i * 8 + tk] = 1.0
        return v, (a * 4 + (t - 3) * 2 + (m + c) % 2) % 12

    X_tr, y_tr = zip(*[gen(False) for _ in range(n_train)])
    X_te, y_te = zip(*[gen(True) for _ in range(n_test)])
    return (
        torch.tensor(np.array(X_tr), device=device),
        torch.tensor(np.array(y_tr), dtype=torch.long, device=device),
        torch.tensor(np.array(X_te), device=device),
        torch.tensor(np.array(y_te), dtype=torch.long, device=device),
        32,
        12,
    )

def make_maze_15x15(n_samples: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    G = 15
    X_list, y_list = [], []
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while len(X_list) < n_samples:
        grid = (rng.rand(G, G) < 0.28).astype(np.float32)
        sr, sc = rng.randint(0, G), rng.randint(0, G)
        gr, gc = rng.randint(0, G), rng.randint(0, G)
        if abs(sr - gr) + abs(sc - gc) < 8:
            continue
        grid[sr, sc], grid[gr, gc] = 0.0, 0.0
        dist = np.full((G, G), 999, dtype=np.int32)
        dist[gr, gc] = 0
        q = [(gr, gc)]
        for r, c in q:
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < G and 0 <= nc < G and grid[nr, nc] == 0.0 and dist[nr, nc] > dist[r, c] + 1:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))
        if 10 <= dist[sr, sc] < 999:
            best_d, best_dir = dist[sr, sc], -1
            for d_idx, (dr, dc) in enumerate(dirs):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < G and 0 <= nc < G and dist[nr, nc] < best_d:
                    best_d, best_dir = dist[nr, nc], d_idx
            if best_dir != -1:
                pos = np.zeros((G, G), dtype=np.float32)
                pos[sr, sc], pos[gr, gc] = 1.0, -1.0
                X_list.append(np.concatenate([grid.flatten(), pos.flatten()]))
                y_list.append(best_dir)
    X = torch.tensor(np.array(X_list), device=device)
    y = torch.tensor(np.array(y_list), dtype=torch.long, device=device)
    sp = int(0.8 * n_samples)
    return X[:sp], y[:sp], X[sp:], y[sp:], G * G * 2, 4

if __name__ == '__main__':
    TASKS = [
        ('BENCHMARK 1: FULL SCAN (Symbolic Logic)', make_scan_data, 64, 35),
        ('BENCHMARK 2: Maze 15x15 (Spatial Pathfinding)', make_maze_15x15, 96, 30),
    ]
    SEEDS = (42, 123, 2026)

    for t_name, data_fn, hid, epochs in TASKS:
        print('\n' + '=' * 90)
        print(t_name)
        print('-' * 90)
        _, _, _, _, in_d, out_d = data_fn(seed=42)
        configs = [
            ('0. Standard Dense MLP (Full k)', (in_d, in_d)),
            ('1. Pure Column-Sparse Net (k=1)', (1, 1)),
            ('2. Pure 2-Handshake Net (k=2)', (2, 2)),
            ('3. Direct Split Net (50% k=1 + 50% k=2)', (1, 2)),
            ('4. Direct Split Net (50% Full + 50% k=1)', (in_d, 1)),
        ]
        res = {lb: {'acc': [], 'active_w': 0} for lb, _ in configs}

        for sd in SEEDS:
            X_tr, y_tr, X_te, y_te, _, _ = data_fn(seed=sd)
            for lb, (k1, k2) in configs:
                torch.manual_seed(sd)
                net = DirectSplitSmallWorldNet(in_d, out_d, hid=hid, k1=k1, k2=k2, seed=sd).to(device)
                active = int(sum((m.mask > 0).sum().item() for m in net.modules() if isinstance(m, KConnectedLinear)) + net.head.weight.numel())
                res[lb]['active_w'] = active

                opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=1e-4)
                best = 0.0
                for _ in range(epochs):
                    net.train()
                    perm = torch.randperm(len(X_tr), device=device)
                    for b in range(0, len(X_tr), 128):
                        idx = perm[b : b + 128]
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[idx]), y_tr[idx]).backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                res[lb]['acc'].append(best)

        for lb, _ in configs:
            print(f"{lb:<44} | Active Weights: {res[lb]['active_w']:6d} | Acc: {np.mean(res[lb]['acc']):5.2f}% ± {np.std(res[lb]['acc']):4.2f}%")
    print('=' * 90)
