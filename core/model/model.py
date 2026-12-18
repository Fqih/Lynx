"""core/model.py — GAT model definition and singleton loader."""

import json
import torch
import torch.nn.functional as F
from pathlib import Path
from torch_geometric.nn import GATConv

# Navigate from core/model/model.py → project root
BASE_DIR = Path(__file__).parent.parent.parent.resolve()


# ── GAT Architecture (matches gat_model_config.json) ──────────────────────────


class GAT(torch.nn.Module):
    """Graph Attention Network for fraud detection.

    Architecture from gat_model_config.json:
      in_channels=14, hidden1=64, hidden2=64, hidden3=48,
      heads1=4, heads2=2, out_channels=2
    """

    def __init__(
        self,
        in_channels: int,
        hidden1: int = 64,
        hidden2: int = 64,
        hidden3: int = 48,
        out_channels: int = 2,
        heads1: int = 4,
        heads2: int = 2,
        dropout: float = 0.3,
        attn_drop: float = 0.2,
    ):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden1, heads=heads1, dropout=attn_drop, concat=True)
        self.norm1 = torch.nn.LayerNorm(hidden1 * heads1)
        self.skip1 = torch.nn.Linear(in_channels, hidden1 * heads1, bias=False)

        self.conv2 = GATConv(
            hidden1 * heads1, hidden2, heads=heads2, dropout=attn_drop, concat=True
        )
        self.norm2 = torch.nn.LayerNorm(hidden2 * heads2)
        self.skip2 = torch.nn.Linear(hidden1 * heads1, hidden2 * heads2, bias=False)

        self.conv3 = GATConv(hidden2 * heads2, hidden3, heads=1, dropout=attn_drop, concat=False)
        self.norm3 = torch.nn.LayerNorm(hidden3)
        self.skip3 = torch.nn.Linear(hidden2 * heads2, hidden3, bias=False)

        self.fc = torch.nn.Linear(hidden3, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, return_attention_weights: bool = False):
        h = (
            self.conv1(x, edge_index)
            if not return_attention_weights
            else self.conv1(x, edge_index, return_attention_weights=True)[0]
        )
        h = F.elu(self.norm1(h + self.skip1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)

        h2 = self.conv2(h, edge_index)
        h2 = F.elu(self.norm2(h2 + self.skip2(h)))
        h2 = F.dropout(h2, p=self.dropout, training=self.training)

        if return_attention_weights:
            h3, attn = self.conv3(h2, edge_index, return_attention_weights=True)
        else:
            h3 = self.conv3(h2, edge_index)

        h3 = F.elu(self.norm3(h3 + self.skip3(h2)))
        out = F.log_softmax(self.fc(h3), dim=1)

        if return_attention_weights:
            return out, attn
        return out


# ── Singleton state ───────────────────────────────────────────────────────────

_model_instance: GAT | None = None
_graph_data: dict | None = None


def load_model(device: torch.device = None) -> GAT:
    """Load GAT model from checkpoint — called once at startup."""
    global _model_instance

    if _model_instance is not None:
        return _model_instance

    if device is None:
        device = torch.device("cpu")

    config_path = BASE_DIR / "models" / "gat_model_config.json"
    weights_path = BASE_DIR / "models" / "gat_fraud_model.pth"

    with open(config_path, "r") as f:
        cfg = json.load(f)

    model = GAT(
        in_channels=cfg["in_channels"],
        hidden1=cfg["hidden1"],
        hidden2=cfg["hidden2"],
        hidden3=cfg["hidden3"],
        out_channels=cfg["out_channels"],
        heads1=cfg["heads1"],
        heads2=cfg["heads2"],
        dropout=cfg["dropout"],
        attn_drop=cfg["attn_drop"],
    )

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    _model_instance = model
    return model


def load_graph(device: torch.device = None) -> dict:
    """Load static graph data — called once at startup.

    Returns:
        {
            "edge_index": Tensor [2, num_edges],
            "feature_cols": list[str],
            "scaler": fitted sklearn scaler,
            "x": Tensor [num_nodes, in_channels],  # all-zero placeholder, updated per transaction
            "node_to_userid": dict[int, int],
        }
    """
    global _graph_data

    if _graph_data is not None:
        return _graph_data

    if device is None:
        device = torch.device("cpu")

    edge_index = torch.load(
        BASE_DIR / "models" / "edge_index.pt",
        map_location=device,
        weights_only=True,
    )

    with open(BASE_DIR / "data" / "feature_cols.json", "r") as f:
        feature_cols = json.load(f)

    import pickle

    scaler_path = BASE_DIR / "data" / "scaler.pkl"
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    # Number of nodes in training graph
    num_nodes = int(edge_index.max()) + 1 if edge_index.numel() > 0 else 0
    num_features = len(feature_cols)

    # Placeholder node features (zeros); real features appended per transaction
    x = torch.zeros(num_nodes, num_features, dtype=torch.float32)

    _graph_data = {
        "edge_index": edge_index,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "x": x,
        "node_to_userid": {},  # index → user_id, populated as transactions come in
        "next_node_idx": num_nodes,  # next new node index
        "live_start_idx": num_nodes,  # first index of the live (append-only) portion
    }

    return _graph_data


def get_graph_state() -> dict:
    """Access singleton graph state."""
    if _graph_data is None:
        raise RuntimeError("Graph not loaded — call load_graph() first")
    return _graph_data
