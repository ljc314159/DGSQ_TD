"""CFSTTN architecture, PRBTD Sec. IV-A Eqs. (1)–(3). Train on historical report means, not test truth."""
import numpy as np
import pandas as pd
import torch
from torch import nn


class CFSTTN(nn.Module):
    def __init__(self, regions, lookback=12, hidden=32, heads=4):
        super().__init__()
        self.regions = regions
        self.lookback = lookback
        self.embed = nn.Linear(1, hidden)
        self.temporal_pos = nn.Parameter(torch.zeros(1, lookback, 1, hidden))
        self.spatial_pos = nn.Parameter(torch.zeros(1, 1, regions, hidden))
        self.temporal = nn.TransformerEncoderLayer(
            hidden,
            heads,
            hidden * 2,
            batch_first=True,
            dropout=0.
        )
        self.spatial = nn.TransformerEncoderLayer(
            hidden,
            heads,
            hidden * 2,
            batch_first=True,
            dropout=0.
        )
        self.conv1 = nn.Conv2d(hidden, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(2 * hidden, hidden, 3, padding=1)
        self.weights = nn.Linear(3 * hidden, 1)
    def forward(self, x):
        B, P, N = x.shape
        h = self.embed(x.unsqueeze(-1)) + self.temporal_pos + self.spatial_pos
        temporal_input = h.transpose(1, 2).reshape(B * N, P, -1)
        temporal_output = self.temporal(temporal_input)
        h = temporal_output.reshape(B, N, P, -1).transpose(1, 2)
        spatial_input = h.reshape(B * P, N, -1)
        spatial_output = self.spatial(spatial_input)
        h = spatial_output.reshape(B, P, N, -1).permute(0, 3, 1, 2)
        a = torch.relu(self.conv1(h))
        second_conv_input = torch.cat([h, a], 1)
        b = torch.relu(self.conv2(second_conv_input))
        combined_features = torch.cat([h, a, b], 1)
        weight_features = combined_features.permute(0, 2, 3, 1)
        logits = self.weights(weight_features).squeeze(-1)
        # Correlation-weight residual multiplication Eq. (2); shared temporal vector.
        weights = logits.mean(dim=2)
        weighted_input = x * weights.unsqueeze(-1)
        return weighted_input.sum(dim=1)


def forecast_panel(
    panel,
    train_end,
    *,
    lookback=12,
    epochs=20,
    seed=17,
    hidden=32,
    heads=4,
    lags=None,
    lr_schedule=False
):
    """Complete chronological panel index=time, columns=regions; train_end is exclusive row index.
    Each test forecast consumes only means strictly before its target. No fitting on test rows.
    """
    if not panel.index.is_monotonic_increasing or not panel.index.is_unique or not panel.columns.is_unique:
        raise ValueError('Panel must be sorted with unique times/regions')
    values = panel.to_numpy(np.float32)
    T, N = values.shape
    lags = list(range(lookback, 0, -1)) if lags is None else list(lags)
    if not lags or any(not isinstance(i, int) or i < 1 for i in lags) or len(set(lags)) != len(lags):
        raise ValueError('Lags must be distinct positive integers')
    lookback = len(lags)
    warmup = max(lags)
    if not np.isfinite(values).all() or not warmup < train_end < T or epochs < 1:
        raise ValueError('Complete panel and nonempty chronological train/test required')
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    # Scale only using training data; no future observations in preprocessing.
    scale = max(float(np.abs(values[:train_end]).mean()), 1e-6)
    z = torch.tensor(values / scale)
    lag_ids = torch.tensor(lags)
    X = torch.stack([z[i - lag_ids] for i in range(warmup, train_end)])
    Y = z[warmup:train_end]
    net = CFSTTN(N, lookback, hidden, heads)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    losses = []
    for epoch in range(epochs):
        net.train()
        batch = []
        if lr_schedule:
            for group in opt.param_groups:
                group['lr'] = .00001 if epoch >= .75 * epochs else (.0001 if epoch >= .5 * epochs else .001)
        for ids in torch.randperm(len(X)).split(32):
            opt.zero_grad()
            loss = torch.nn.functional.l1_loss(net(X[ids]), Y[ids])
            loss.backward()
            opt.step()
            batch.append(float(loss.detach()))
        losses.append(float(np.mean(batch)))
    net.eval()
    with torch.no_grad():
        pred = net(torch.stack([z[i - lag_ids] for i in range(train_end, T)])).numpy() * scale
    result = pd.DataFrame(
        pred,
        index=panel.index[train_end:],
        columns=panel.columns
    ).rename_axis(index='time', columns='region').stack().rename('prediction').reset_index()
    return result, net, losses


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('--reports', required=True)
    p.add_argument(
        '--train-end',
        type=int
    )
    p.add_argument('--lookback', type=int, default=12)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    d = pd.read_csv(a.reports)
    d['time'] = pd.to_datetime(d.time, errors='raise')
    panel = d.groupby(['time', 'region']).value.mean().unstack().sort_index()
    train_end = a.train_end if a.train_end is not None else int(len(panel) * .8)
    f, net, loss = forecast_panel(
        panel,
        train_end,
        lookback=a.lookback,
        epochs=a.epochs,
        seed=a.seed
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / 'forecasts.csv', index=False)
    d[d.time.isin(panel.index[:train_end])].to_csv(out / 'train_reports.csv', index=False)
    d[d.time.isin(panel.index[train_end:])].to_csv(out / 'validation_reports.csv', index=False)
    (out / 'split.json').write_text(__import__('json').dumps(dict(
        method='chronological',
        train_slots=train_end,
        validation_slots=len(panel) - train_end,
        train_fraction=train_end / len(panel),
        training_last_time=str(panel.index[train_end - 1]),
        validation_first_time=str(panel.index[train_end])
    ), indent=2) + '\n')
    torch.save(net.state_dict(), out / 'cfsttn.pt')
    pd.DataFrame({'train_mae_scaled':loss}).to_csv(out / 'training.csv', index=False)
