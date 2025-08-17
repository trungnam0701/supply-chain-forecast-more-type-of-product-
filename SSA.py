import numpy as np

class SSA:
    def __init__(self, series, window_length):
        self.series = np.array(series, dtype=float)
        self.L = window_length
        self.N = len(series)
        self.K = self.N - self.L + 1

    def embed(self):
        """Bước 1: Tạo ma trận quỹ đạo"""
        X = np.zeros((self.L, self.K))
        for i in range(self.K):
            X[:, i] = self.series[i:i+self.L]
        self.X = X
        return X

    def decompose(self):
        """Bước 2: Phân rã SVD"""
        U, s, VT = np.linalg.svd(self.X)
        self.U, self.s, self.VT = U, s, VT
        self.energy_ratio = (s**2 / np.sum(s**2)) * 100
        return U, s, VT

    def reconstruct(self, ranks):
        """Bước 3 & 4: Tái tạo chuỗi từ các thành phần được chọn"""
        if isinstance(ranks, int):
            ranks = [ranks]

        X_reconstruct = np.zeros_like(self.X)
        for i in ranks:
            X_reconstruct += self.s[i] * np.outer(self.U[:, i], self.VT[i, :])
        self.X_reconstruct = X_reconstruct

        # Diagonal averaging
        reconstructed = []
        for k in range(self.L + self.K - 1):
            diag = []
            for i in range(max(0, k - self.K + 1), min(self.L, k + 1)):
                diag.append(X_reconstruct[i, k - i])
            reconstructed.append(np.mean(diag))
        return np.array(reconstructed)

    def get_energy(self):
        """Trả về tỷ lệ năng lượng của từng thành phần"""
        return self.energy_ratio
