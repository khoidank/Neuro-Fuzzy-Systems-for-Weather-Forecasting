import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR


class MLPRegressorTorch(nn.Module):
    """Mạng nơron truyền thẳng (MLP) """

    def __init__(self, in_features: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_predict_mlp(
    X_train,
    y_train,
    X_test,
    hidden_dim: int = 32,
    epochs: int = 150,
    lr: float = 0.005,
    random_state: int = 42,
):
    """Huấn luyện và dự báo bằng mô hình MLP (Artificial Neural Network)."""
    torch.manual_seed(random_state)
    model = MLPRegressorTorch(in_features=X_train.shape[1], hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_tr_t), y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_pred = model(X_te_t).numpy().reshape(-1)
    return y_pred


def get_sklearn_baselines(random_state: int = 42) -> dict:
    """
    Khởi tạo bộ các mô hình hồi quy đối chứng truyền thống (scikit-learn)
    để so sánh hiệu năng với ANFIS.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=random_state,
        ),
        "SVR (RBF)": SVR(kernel="rbf", C=10.0, epsilon=0.02),
    }