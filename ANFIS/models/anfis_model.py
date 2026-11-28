import torch
import torch.nn as nn


class ANFIS(nn.Module):
    """
    Kiến trúc mạng ANFIS 5 lớp theo hệ suy diễn mờ Takagi-Sugeno bậc 1.

    Các lớp tính toán:
        - Lớp 1 (Fuzzification): Tính độ thuộc bằng hàm Gaussian (hoặc Generalized Bell).
        - Lớp 2 (Rule Firing Strength): Tính cường độ kích hoạt w_k của từng luật mờ IF-THEN.
        - Lớp 3 (Normalization): Chuẩn hóa trọng số kích hoạt w_bar_k = w_k / sum(w).
        - Lớp 4 (Consequent): Nhân trọng số chuẩn hóa với hàm tuyến tính bậc 1 Takagi-Sugeno.
        - Lớp 5 (Summation Output): Tổng hợp đầu ra dự báo y_hat = sum(w_bar_k * f_k).
    """

    def __init__(self, n_inputs=3, n_mfs=3, mf_type="gauss"):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.mf_type = mf_type
        self.n_rules = n_mfs ** n_inputs  # Tổng số luật mờ theo phân hoạch lưới (M^N)

        # Tham số tiền đề (Premise parameters) học bằng Gradient Descent
        # Khởi tạo tâm trải đều trong miền chuẩn hóa [0.15, 0.85]
        init_centers = torch.linspace(0.15, 0.85, n_mfs).unsqueeze(0).repeat(n_inputs, 1)
        self.centers = nn.Parameter(init_centers)
        self.sigmas = nn.Parameter(torch.full((n_inputs, n_mfs), 0.22))

        if mf_type == "gbell":
            self.slopes = nn.Parameter(torch.full((n_inputs, n_mfs), 2.0))

        # Tham số hệ quả (Consequent parameters) giải trực tiếp bằng LSE ở lượt đi
        # Mỗi luật có (n_inputs + 1) hệ số tuyến tính: p1*x1 + p2*x2 + ... + s
        self.register_buffer(
            "theta", torch.zeros((self.n_rules * (n_inputs + 1), 1))
        )

    def fuzzify(self, x):
        """Lớp 1: Tính độ thuộc của từng biến đầu vào vào các tập mờ."""
        x_exp = x.unsqueeze(2)  # (batch_size, n_inputs, 1)
        sigma_safe = self.sigmas.abs() + 1e-5

        if self.mf_type == "gbell":
            b_safe = self.slopes.abs() + 1e-5
            mu = 1.0 / (1.0 + torch.abs((x_exp - self.centers) / sigma_safe) ** (2.0 * b_safe))
        else:
            # Mặc định: Hàm thuộc Gaussian
            mu = torch.exp(-0.5 * ((x_exp - self.centers) / sigma_safe) ** 2)
        return mu  # (batch_size, n_inputs, n_mfs)

    def compute_design_matrix(self, x):
        """Thực thi Lớp 1 -> Lớp 4 và xây dựng ma trận thiết kế A cho bước LSE."""
        batch_size = x.shape[0]

        # Lớp 1 (Fuzzification Layer)
        mu = self.fuzzify(x)  # (batch_size, n_inputs, n_mfs)

        # Lớp 2 (Rule Firing Strength Layer): Tích độ thuộc tạo thành n_rules luật
        w = mu[:, 0, :]
        for i in range(1, self.n_inputs):
            w = (w.unsqueeze(2) * mu[:, i, :].unsqueeze(1)).reshape(batch_size, -1)

        # Lớp 3 (Normalization Layer): Chuẩn hóa trọng số kích hoạt
        w_sum = w.sum(dim=1, keepdim=True) + 1e-8
        w_bar = w / w_sum  # (batch_size, n_rules)

        # Lớp 4 (Consequent Layer): Kết hợp w_bar với vector đầu vào mở rộng [x, 1]
        ones = torch.ones((batch_size, 1), dtype=x.dtype, device=x.device)
        x_aug = torch.cat([x, ones], dim=1)  # (batch_size, n_inputs + 1)
        A = (w_bar.unsqueeze(2) * x_aug.unsqueeze(1)).reshape(batch_size, -1)
        return A

    def forward(self, x):
        """Lớp 5 (Summation Output Layer): Tính đầu ra dự báo."""
        A = self.compute_design_matrix(x)
        return A @ self.theta