"""LSTM that reads the last 48 hours and forecasts every output 24 hours ahead.

Regression outputs are learned as the change from the current value, scaled; the chance of
rain is learned as a yes/no with a logistic output.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import OUTPUTS, truth
from .models import clip

INPUTS = ["aqi", "pm2_5", "pm10", "o3", "no2", "temperature_c", "humidity_pct",
          "precipitation_mm", "wind_speed_ms", "wind_u", "wind_v", "pressure_hpa",
          "cloud_cover_pct", "uv_index", "hour_sin", "hour_cos", "year_sin", "year_cos"]
REGRESSION = [name for name in OUTPUTS if name != "rain_probability"]


class _Net(nn.Module):
    def __init__(self, n_in, n_out, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class LstmModel:
    name = "lstm"

    def __init__(self, window=48, hidden=64, dropout=0.2, epochs=30, patience=5, seed=42):
        self.window, self.hidden, self.dropout = window, hidden, dropout
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def _has_history(self, table, rows):
        """True where the full window before a row is in the table without gaps."""
        position = table.index.get_indexer(rows)
        start = position - self.window + 1
        ok = (position >= 0) & (start >= 0)
        span = table.index[position[ok]] - table.index[start[ok]]
        ok[ok] = span == pd.Timedelta(hours=self.window - 1)
        return ok

    def _windows(self, table, rows):
        """One (window x inputs) block per forecast row, from scaled inputs."""
        if not self._has_history(table, rows).all():
            raise ValueError(f"every row needs the {self.window} hours before it without gaps")
        X = ((table[INPUTS] - self.mean) / self.std).to_numpy(np.float32)
        position = table.index.get_indexer(rows)
        return torch.from_numpy(X[position[:, None] + np.arange(-self.window + 1, 1)])

    @staticmethod
    def _change(df):
        """How much each regression output moves over the next 24 hours."""
        real = truth(df)
        return pd.DataFrame({n: real[n] - df[n] for n in REGRESSION})

    def fit(self, df):
        torch.manual_seed(self.seed)
        torch.set_num_threads(4)
        self.mean, self.std = df[INPUTS].mean(), df[INPUTS].std().replace(0, 1)
        change = self._change(df)
        self.y_mean, self.y_std = change.mean(), change.std().replace(0, 1)

        rows = df.index[self._has_history(df, df.index)]
        X = self._windows(df, rows)
        y = np.column_stack([((change.loc[rows] - self.y_mean) / self.y_std).to_numpy(),
                             truth(df.loc[rows])["rain_probability"]])
        y = torch.from_numpy(y.astype(np.float32))

        # the newest 10% of training rows decide when to stop, so validation stays untouched
        cut = int(len(rows) * 0.9)
        net = _Net(len(INPUTS), y.shape[1], self.hidden, self.dropout)
        optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        best, best_state, waited = np.inf, None, 0
        for _ in range(self.epochs):
            net.train()
            for batch in torch.randperm(cut).split(256):
                optimiser.zero_grad()
                self._loss(net(X[batch]), y[batch]).backward()
                optimiser.step()
            net.eval()
            with torch.no_grad():
                loss = self._loss(net(X[cut:]), y[cut:]).item()
            if loss < best - 1e-4:
                best, waited = loss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    @staticmethod
    def _loss(out, y):
        reg, rain = out[:, :-1], out[:, -1]
        known = ~torch.isnan(y)
        mse = ((reg - torch.nan_to_num(y[:, :-1])) ** 2)[known[:, :-1]].mean()
        k = known[:, -1]
        bce = nn.functional.binary_cross_entropy_with_logits(rain[k], y[k, -1]) if k.any() else 0.0
        return mse + bce

    def predict(self, df, past=None):
        """`past` must hold at least the 47 hours before the first row of `df`."""
        table = df if past is None else past.loc[df.index[0] - pd.Timedelta(hours=self.window - 1):df.index[-1]]
        with torch.no_grad():
            out = self.net(self._windows(table, df.index)).numpy()
        result = pd.DataFrame(index=df.index)
        for i, name in enumerate(REGRESSION):
            result[name] = df[name] + out[:, i] * self.y_std[name] + self.y_mean[name]
        result["rain_probability"] = 1 / (1 + np.exp(-out[:, -1]))
        return clip(result[OUTPUTS])
