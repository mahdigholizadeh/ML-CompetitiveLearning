# -*- coding: utf-8 -*-
"""
Created on Sun Jul  5 18:30:26 2026

@author: mahdi
"""

"""
Competition-Based Neural Networks Project
MNIST Classification Pipeline
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, confusion_matrix
import time

# ============================================================
# SECTION 0: DATA LOADING & PREPROCESSING
# ============================================================

def load_mnist(n_train=5000, n_test=1000):
    """Load and normalize MNIST."""
    print("Loading MNIST...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist.data / 255.0, mnist.target.astype(int)
    
    # Shuffle
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]
    
    X_train, y_train = X[:n_train], y[:n_train]
    X_test,  y_test  = X[n_train:n_train+n_test], y[n_train:n_train+n_test]
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test


# ============================================================
# SECTION 1: PCA REDUCTION
# ============================================================

def apply_pca(X_train, X_test, n_components=20):
    """Apply PCA to reduce dimensionality."""
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)
    
    # Plot explained variance
    fig, ax = plt.subplots(figsize=(8, 4))
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(range(1, n_components+1), cumvar, 'b-o', markersize=4)
    ax.axhline(0.90, color='r', linestyle='--', label='90% threshold')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Explained Variance')
    ax.set_title('PCA Explained Variance')
    ax.legend()
    plt.tight_layout()
    plt.savefig('pca_variance.png', dpi=150)
    plt.show()
    
    components_90 = np.argmax(cumvar >= 0.90) + 1
    print(f"Components for 90% variance: {components_90}")
    return X_train_pca, X_test_pca, pca


# ============================================================
# SECTION 2: K-MEANS FROM SCRATCH
# ============================================================

class KMeans:
    """K-Means clustering from scratch."""
    
    def __init__(self, K=10, max_iter=300, n_restarts=10):
        self.K = K
        self.max_iter = max_iter
        self.n_restarts = n_restarts
        self.centers_ = None
        self.labels_  = None
    
    def _init_centers(self, X):
        """Random initialization."""
        idx = np.random.choice(len(X), self.K, replace=False)
        return X[idx].copy()
    
    def _assign(self, X, centers):
        """Assign each sample to nearest center."""
        # Efficient vectorized distance computation
        dists = np.sum((X[:, None, :] - centers[None, :, :])**2, axis=2)
        return np.argmin(dists, axis=1)
    
    def _update_centers(self, X, labels):
        """Recompute centers as cluster means."""
        centers = np.zeros((self.K, X.shape[1]))
        for k in range(self.K):
            mask = labels == k
            if mask.sum() > 0:
                centers[k] = X[mask].mean(axis=0)
        return centers
    
    def _distortion(self, X, labels, centers):
        """Total within-cluster sum of squared distances."""
        total = 0.0
        for k in range(self.K):
            mask = labels == k
            if mask.sum() > 0:
                total += np.sum((X[mask] - centers[k])**2)
        return total
    
    def fit(self, X):
        """Run K-Means with multiple restarts."""
        best_distortion = np.inf
        best_centers = None
        best_labels  = None
        best_history = None
        
        for restart in range(self.n_restarts):
            centers  = self._init_centers(X)
            history  = []
            
            for iteration in range(self.max_iter):
                labels   = self._assign(X, centers)
                new_centers = self._update_centers(X, labels)
                dist     = self._distortion(X, labels, new_centers)
                history.append(dist)
                
                if np.allclose(centers, new_centers, atol=1e-6):
                    print(f"  Restart {restart+1}: Converged at iter {iteration+1}, "
                          f"distortion={dist:.2f}")
                    break
                centers = new_centers
            
            if dist < best_distortion:
                best_distortion = dist
                best_centers    = centers.copy()
                best_labels     = labels.copy()
                best_history    = history
        
        self.centers_ = best_centers
        self.labels_  = best_labels
        self.history_ = best_history
        print(f"\nBest distortion: {best_distortion:.2f}")
        return self
    
    def predict(self, X):
        return self._assign(X, self.centers_)
    
    def plot_convergence(self):
        plt.figure(figsize=(7, 4))
        plt.plot(self.history_, 'b-')
        plt.xlabel('Iteration')
        plt.ylabel('Total Distortion')
        plt.title('K-Means Convergence (Best Restart)')
        plt.tight_layout()
        plt.savefig('kmeans_convergence.png', dpi=150)
        plt.show()


# ============================================================
# SECTION 3: KOHONEN SOM
# ============================================================

class KohonenSOM:
    """
    2D Kohonen Self-Organizing Map.
    Grid: rows x cols neurons, each with weight vector in R^d.
    """
    
    def __init__(self, rows=10, cols=10, dim=20,
                 alpha_init=0.5, alpha_final=0.01,
                 sigma_init=5.0, sigma_final=0.5,
                 T_max=50000):
        self.rows = rows
        self.cols = cols
        self.dim  = dim
        self.T_max = T_max
        
        # Decay constants
        self.alpha_init  = alpha_init
        self.alpha_final = alpha_final
        self.sigma_init  = sigma_init
        self.sigma_final = sigma_final
        
        # Initialize weights randomly or from K-Means
        self.W = np.random.rand(rows, cols, dim)
        
        # Grid positions
        r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
        self.grid_pos = np.stack([r, c], axis=-1).reshape(-1, 2)  # (rows*cols, 2)
        self.W_flat   = self.W.reshape(-1, dim)  # (rows*cols, dim)
    
    def init_from_kmeans(self, centers):
        """Initialize with K-Means centers (up to rows*cols)."""
        n = min(len(centers), self.rows * self.cols)
        self.W_flat[:n] = centers[:n]
        self.W = self.W_flat.reshape(self.rows, self.cols, self.dim)
    
    def _alpha(self, t):
        return self.alpha_init * (self.alpha_final / self.alpha_init) ** (t / self.T_max)
    
    def _sigma(self, t):
        return self.sigma_init * (self.sigma_final / self.sigma_init) ** (t / self.T_max)
    
    def _bmu(self, x):
        """Find Best Matching Unit index (flat)."""
        dists = np.sum((self.W_flat - x)**2, axis=1)
        return np.argmin(dists)
    
    def _neighbourhood(self, bmu_idx, sigma):
        """Gaussian neighbourhood function for all neurons."""
        bmu_pos = self.grid_pos[bmu_idx]
        grid_dists_sq = np.sum((self.grid_pos - bmu_pos)**2, axis=1)
        return np.exp(-grid_dists_sq / (2 * sigma**2))
    
    def train(self, X, seed=42):
        """Train the SOM."""
        np.random.seed(seed)
        N = len(X)
        
        self.quant_errors = []
        
        for t in range(self.T_max):
            # Pick random sample
            x = X[np.random.randint(N)]
            
            alpha = self._alpha(t)
            sigma = self._sigma(t)
            
            # Find BMU
            bmu_idx = self._bmu(x)
            
            # Neighbourhood values
            h = self._neighbourhood(bmu_idx, sigma)  # shape (rows*cols,)
            
            # Update all weights
            self.W_flat += alpha * h[:, None] * (x - self.W_flat)
            
            # Track quantization error every 1000 steps
            if t % 1000 == 0:
                sample_idx = np.random.choice(N, 100, replace=False)
                qe = np.mean([np.min(np.sum((self.W_flat - X[i])**2, axis=1))**0.5
                              for i in sample_idx])
                self.quant_errors.append(qe)
                if t % 10000 == 0:
                    print(f"  t={t:6d}, alpha={alpha:.4f}, sigma={sigma:.4f}, QE={qe:.4f}")
        
        self.W = self.W_flat.reshape(self.rows, self.cols, self.dim)
        print("Training complete.")
    
    def map_data(self, X):
        """For each sample, return (bmu_row, bmu_col)."""
        bmu_indices = [self._bmu(x) for x in X]
        rows = [self.grid_pos[i][0] for i in bmu_indices]
        cols = [self.grid_pos[i][1] for i in bmu_indices]
        return np.array(rows), np.array(cols)
    
    def u_matrix(self):
        """Compute the U-Matrix."""
        U = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                neighbors = []
                for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        neighbors.append(np.linalg.norm(
                            self.W[r, c] - self.W[nr, nc]))
                U[r, c] = np.mean(neighbors)
        return U
    
    def hit_map(self, X):
        """Count hits per neuron."""
        H = np.zeros((self.rows, self.cols), dtype=int)
        bmu_rows, bmu_cols = self.map_data(X)
        for r, c in zip(bmu_rows, bmu_cols):
            H[r, c] += 1
        return H
    
    def label_map(self, X, y):
        """Plurality label per neuron."""
        L = -np.ones((self.rows, self.cols), dtype=int)
        counts = np.zeros((self.rows, self.cols, 10), dtype=int)
        bmu_rows, bmu_cols = self.map_data(X)
        for r, c, label in zip(bmu_rows, bmu_cols, y):
            counts[r, c, label] += 1
        for r in range(self.rows):
            for c in range(self.cols):
                if counts[r, c].sum() > 0:
                    L[r, c] = np.argmax(counts[r, c])
        return L
    
    def plot_u_matrix(self):
        U = self.u_matrix()
        plt.figure(figsize=(7, 6))
        plt.imshow(U, cmap='bone_r', interpolation='nearest')
        plt.colorbar(label='Mean neighbor distance')
        plt.title('SOM U-Matrix')
        plt.tight_layout()
        plt.savefig('som_umatrix.png', dpi=150)
        plt.show()
    
    def plot_label_map(self, X, y):
        L = self.label_map(X, y)
        cmap = plt.cm.get_cmap('tab10', 10)
        plt.figure(figsize=(7, 6))
        plt.imshow(L, cmap=cmap, vmin=-0.5, vmax=9.5, interpolation='nearest')
        plt.colorbar(ticks=range(10), label='Digit')
        plt.title('SOM Label Map')
        plt.tight_layout()
        plt.savefig('som_labelmap.png', dpi=150)
        plt.show()
    
    def topographic_error(self, X):
        """Fraction of samples where 1st and 2nd BMU are not adjacent."""
        errors = 0
        for x in X:
            dists = np.sum((self.W_flat - x)**2, axis=1)
            sorted_idx = np.argsort(dists)
            bmu1, bmu2 = sorted_idx[0], sorted_idx[1]
            pos1, pos2 = self.grid_pos[bmu1], self.grid_pos[bmu2]
            if np.sum(np.abs(pos1 - pos2)) > 1:
                errors += 1
        return errors / len(X)


# ============================================================
# SECTION 4: LVQ1 AND LVQ2.1
# ============================================================

class LVQ1:
    """Learning Vector Quantization 1."""
    
    def __init__(self, n_classes=10, n_prototypes_per_class=1,
                 alpha_init=0.1, alpha_final=0.01, T_max=10000):
        self.n_classes = n_classes
        self.npc       = n_prototypes_per_class
        self.alpha_init  = alpha_init
        self.alpha_final = alpha_final
        self.T_max = T_max
        self.prototypes = None
        self.proto_labels = None
    
    def _alpha(self, t):
        return self.alpha_init * (self.alpha_final / self.alpha_init) ** (t / self.T_max)
    
    def init_from_som(self, som, X, y):
        """Initialize one prototype per class from SOM."""
        H = som.hit_map(X)
        bmu_rows, bmu_cols = som.map_data(X)
        
        proto_list  = []
        label_list  = []
        
        for cls in range(self.n_classes):
            # Find neurons that map mostly to this class
            cls_mask  = y == cls
            cls_bmu_r = bmu_rows[cls_mask]
            cls_bmu_c = bmu_cols[cls_mask]
            
            # Most frequent neuron for this class
            counts = {}
            for r, c in zip(cls_bmu_r, cls_bmu_c):
                counts[(r,c)] = counts.get((r,c), 0) + 1
            
            best_neurons = sorted(counts.keys(), key=lambda k: -counts[k])
            for j in range(min(self.npc, len(best_neurons))):
                nr, nc = best_neurons[j]
                proto_list.append(som.W[nr, nc].copy())
                label_list.append(cls)
        
        self.prototypes  = np.array(proto_list)
        self.proto_labels = np.array(label_list)
    
    def _find_winner(self, x):
        dists = np.sum((self.prototypes - x)**2, axis=1)
        return np.argmin(dists)
    
    def train(self, X, y, X_val=None, y_val=None):
        """Train LVQ1."""
        N = len(X)
        acc_history = []
        
        for t in range(self.T_max):
            alpha = self._alpha(t)
            
            # Random sample
            i = np.random.randint(N)
            x, label = X[i], y[i]
            
            winner_idx = self._find_winner(x)
            
            if self.proto_labels[winner_idx] == label:
                # Correct: attract
                self.prototypes[winner_idx] += alpha * (x - self.prototypes[winner_idx])
            else:
                # Incorrect: repel
                self.prototypes[winner_idx] -= alpha * (x - self.prototypes[winner_idx])
            
            # Validation accuracy
            if X_val is not None and t % 500 == 0:
                acc = self.score(X_val, y_val)
                acc_history.append((t, acc))
                if t % 2000 == 0:
                    print(f"  LVQ1 t={t}, alpha={alpha:.5f}, val_acc={acc:.4f}")
        
        self.acc_history = acc_history
        return self
    
    def predict(self, X):
        preds = []
        for x in X:
            w = self._find_winner(x)
            preds.append(self.proto_labels[w])
        return np.array(preds)
    
    def score(self, X, y):
        return np.mean(self.predict(X) == y)


class LVQ21(LVQ1):
    """LVQ 2.1 with window-based boundary refinement."""
    
    def __init__(self, window=0.3, **kwargs):
        super().__init__(**kwargs)
        self.window = window
    
    def train(self, X, y, X_val=None, y_val=None):
        """Train LVQ2.1."""
        N = len(X)
        acc_history = []
        
        for t in range(self.T_max):
            alpha = self._alpha(t)
            i = np.random.randint(N)
            x, label = X[i], y[i]
            
            dists = np.sum((self.prototypes - x)**2, axis=1)
            sorted_idx = np.argsort(dists)
            
            # Two closest prototypes
            c1_idx, c2_idx = sorted_idx[0], sorted_idx[1]
            d1, d2 = np.sqrt(dists[c1_idx]), np.sqrt(dists[c2_idx])
            
            c1_label = self.proto_labels[c1_idx]
            c2_label = self.proto_labels[c2_idx]
            
            # Window condition: min(d1/d2, d2/d1) > (1-window)/(1+window)
            ratio = min(d1/d2, d2/d1)
            threshold = (1 - self.window) / (1 + self.window)
            
            if ratio > threshold:
                # Input is near boundary — apply LVQ2.1 rule
                if c1_label == label and c2_label != label:
                    # c1 correct, c2 wrong
                    self.prototypes[c1_idx] += alpha * (x - self.prototypes[c1_idx])
                    self.prototypes[c2_idx] -= alpha * (x - self.prototypes[c2_idx])
                elif c2_label == label and c1_label != label:
                    # c2 correct, c1 wrong
                    self.prototypes[c2_idx] += alpha * (x - self.prototypes[c2_idx])
                    self.prototypes[c1_idx] -= alpha * (x - self.prototypes[c1_idx])
            
            if X_val is not None and t % 500 == 0:
                acc = self.score(X_val, y_val)
                acc_history.append((t, acc))
        
        self.acc_history = acc_history
        return self


# ============================================================
# SECTION 5: HAMMING NETWORK
# ============================================================

class HammingNetwork:
    """Hamming Network for pattern recall."""
    
    def __init__(self, prototypes, eps=None):
        """
        prototypes: (P, n) array of ±1 patterns
        eps: MaxNet inhibition. Default: 1/P
        """
        self.P = prototypes  # (P, n)
        self.n = prototypes.shape[1]
        self.n_proto = prototypes.shape[0]
        self.eps = eps if eps is not None else 1.0 / self.n_proto
    
    def layer1_output(self, x):
        """Dot product similarity, scaled to [0, n]."""
        return (self.n + self.P @ x) / (2 * self.n)
    
    def maxnet(self, y, max_iter=100):
        """Run MaxNet until one winner."""
        y = y.copy()
        for _ in range(max_iter):
            y_new = y - self.eps * (y.sum() - y)
            y_new = np.maximum(0, y_new)
            if np.sum(y_new > 0) <= 1:
                break
            y = y_new
        return np.argmax(y_new)
    
    def classify(self, x):
        y0 = self.layer1_output(x)
        return self.maxnet(y0)
    
    def accuracy_vs_noise(self, X_test, y_test, noise_levels):
        """Test accuracy at multiple salt-and-pepper noise levels."""
        results = {}
        for noise in noise_levels:
            correct = 0
            for x, label in zip(X_test, y_test):
                # Add salt-and-pepper noise
                x_noisy = x.copy()
                mask = np.random.rand(len(x)) < noise
                x_noisy[mask] = -x_noisy[mask]  # flip bits
                pred = self.classify(x_noisy)
                correct += (pred == label)
            results[noise] = correct / len(X_test)
            print(f"  Noise={noise*100:.0f}%: accuracy={results[noise]:.4f}")
        return results


# ============================================================
# SECTION 6: DISCRETE HOPFIELD NETWORK
# ============================================================

class DiscreteHopfield:
    """Discrete (synchronous) Hopfield Network with ±1 states."""
    
    def __init__(self, n):
        self.n = n
        self.W = np.zeros((n, n))
    
    def train(self, patterns):
        """Store patterns using Hebb outer-product rule."""
        P = len(patterns)
        self.W = np.zeros((self.n, self.n))
        for p in patterns:
            self.W += np.outer(p, p)
        self.W /= self.n
        np.fill_diagonal(self.W, 0)  # No self-connections
    
    def recall(self, x, max_iter=20):
        """Synchronous update until convergence."""
        state = x.copy()
        for _ in range(max_iter):
            new_state = np.sign(self.W @ state)
            new_state[new_state == 0] = 1  # Break ties
            if np.array_equal(new_state, state):
                break
            state = new_state
        return state
    
    def classify(self, x, prototypes):
        """Recall then find nearest prototype."""
        recalled = self.recall(x)
        dists = [np.sum((recalled - p)**2) for p in prototypes]
        return np.argmin(dists)


# ============================================================
# SECTION 7: MAIN PIPELINE
# ============================================================

def main():
    np.random.seed(2024)
    
    # ── Load Data ──────────────────────────────────────────
    X_train, y_train, X_test, y_test = load_mnist(n_train=5000, n_test=1000)
    
    # Validation split
    X_val, y_val = X_train[4000:], y_train[4000:]
    X_train, y_train = X_train[:4000], y_train[:4000]
    
    # ── Phase 1: PCA + K-Means ─────────────────────────────
    print("\n=== PHASE 1: PCA + K-MEANS ===")
    X_tr_pca, X_te_pca, pca = apply_pca(X_train, X_test, n_components=20)
    X_va_pca = pca.transform(X_val)
    
    km = KMeans(K=10, n_restarts=5)
    km.fit(X_tr_pca)
    km.plot_convergence()
    
    km_labels = km.labels_
    ari_km = adjusted_rand_score(y_train, km_labels)
    print(f"\nK-Means ARI with true labels: {ari_km:.4f}")
    
    # Visualize centroids
    if pca.n_components_ >= 20:
        centers_original = pca.inverse_transform(km.centers_)
        fig, axes = plt.subplots(2, 5, figsize=(12, 5))
        for i, ax in enumerate(axes.flat):
            ax.imshow(centers_original[i].reshape(28, 28), cmap='gray')
            ax.set_title(f'Cluster {i}')
            ax.axis('off')
        plt.suptitle('K-Means Cluster Centroids (Reconstructed)')
        plt.tight_layout()
        plt.savefig('kmeans_centroids.png', dpi=150)
        plt.show()
    
    # ── Phase 2: Kohonen SOM ───────────────────────────────
    print("\n=== PHASE 2: KOHONEN SOM ===")
    som = KohonenSOM(rows=10, cols=10, dim=20, T_max=30000)
    
    # Initialize from K-Means (K=100)
    km100 = KMeans(K=100, n_restarts=3)
    km100.fit(X_tr_pca)
    som.init_from_kmeans(km100.centers_)
    
    start = time.time()
    som.train(X_tr_pca, seed=2024)
    print(f"SOM training time: {time.time()-start:.1f}s")
    
    # Visualizations
    som.plot_u_matrix()
    som.plot_label_map(X_tr_pca, y_train)
    
    # Hit map
    H = som.hit_map(X_tr_pca)
    plt.figure(figsize=(6, 5))
    plt.imshow(H, cmap='hot_r', interpolation='nearest')
    plt.colorbar(label='Hit count')
    plt.title('SOM Hit Map')
    plt.tight_layout()
    plt.savefig('som_hitmap.png', dpi=150)
    plt.show()
    
    # Metrics
    qe = np.mean([np.min(np.sum((som.W_flat - x)**2, axis=1))**0.5
                  for x in X_tr_pca[:500]])
    te = som.topographic_error(X_tr_pca[:500])
    print(f"SOM Quantization Error: {qe:.4f}")
    print(f"SOM Topographic Error:  {te:.4f}")
    
    # ── Phase 3: LVQ ───────────────────────────────────────
    print("\n=== PHASE 3: LVQ ===")
    
    lvq1 = LVQ1(n_classes=10, n_prototypes_per_class=1, T_max=10000)
    lvq1.init_from_som(som, X_tr_pca, y_train)
    lvq1.train(X_tr_pca, y_train, X_val=X_va_pca, y_val=y_val)
    acc_lvq1 = lvq1.score(X_te_pca, y_test)
    print(f"\nLVQ1 (1 proto/class) test accuracy: {acc_lvq1:.4f}")
    
    lvq1_5 = LVQ1(n_classes=10, n_prototypes_per_class=5, T_max=10000)
    lvq1_5.init_from_som(som, X_tr_pca, y_train)
    lvq1_5.train(X_tr_pca, y_train, X_val=X_va_pca, y_val=y_val)
    acc_lvq1_5 = lvq1_5.score(X_te_pca, y_test)
    print(f"LVQ1 (5 proto/class) test accuracy: {acc_lvq1_5:.4f}")
    
    lvq21 = LVQ21(n_classes=10, n_prototypes_per_class=2, window=0.3, T_max=10000)
    lvq21.init_from_som(som, X_tr_pca, y_train)
    lvq21.train(X_tr_pca, y_train, X_val=X_va_pca, y_val=y_val)
    acc_lvq21 = lvq21.score(X_te_pca, y_test)
    print(f"LVQ2.1 (2 proto/class) test accuracy: {acc_lvq21:.4f}")
    
    # Confusion matrix for LVQ1
    y_pred_lvq1 = lvq1.predict(X_te_pca)
    cm = confusion_matrix(y_test, y_pred_lvq1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('LVQ1 Confusion Matrix')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=8)
    plt.tight_layout()
    plt.savefig('lvq1_confusion.png', dpi=150)
    plt.show()
    
    # ── Phase 4: Hamming + Hopfield ────────────────────────
    print("\n=== PHASE 4: HAMMING + HOPFIELD ===")
    
    # Binarized prototypes
    proto_images = np.zeros((10, 784))
    for cls in range(10):
        mask = y_train == cls
        avg = X_train[mask].mean(axis=0)
        proto_images[cls] = np.where(avg > 0.5, 1, -1)
    
    hamming = HammingNetwork(proto_images, eps=1.0/784)
    hopfield = DiscreteHopfield(n=784)
    hopfield.train(proto_images)
    
    # Test on subset
    X_test_bin = np.where(X_test > 0.5, 1, -1)
    noise_levels = [0.05, 0.10, 0.20, 0.30, 0.40]
    
    print("Hamming Network:")
    hamming_results = hamming.accuracy_vs_noise(X_test_bin[:200], y_test[:200], noise_levels)
    
    print("\nHopfield Network:")
    hopfield_results = {}
    for noise in noise_levels:
        correct = 0
        for x, label in zip(X_test_bin[:100], y_test[:100]):
            x_noisy = x.copy()
            mask = np.random.rand(784) < noise
            x_noisy[mask] = -x_noisy[mask]
            pred = hopfield.classify(x_noisy, proto_images)
            correct += (pred == label)
        hopfield_results[noise] = correct / 100
        print(f"  Noise={noise*100:.0f}%: accuracy={hopfield_results[noise]:.4f}")
    
    # Plot accuracy vs noise
    plt.figure(figsize=(7, 5))
    plt.plot([n*100 for n in noise_levels], list(hamming_results.values()), 'b-o', label='Hamming')
    plt.plot([n*100 for n in noise_levels], list(hopfield_results.values()), 'r-s', label='Hopfield')
    plt.xlabel('Noise Level (%)')
    plt.ylabel('Classification Accuracy')
    plt.title('Hamming vs Hopfield: Accuracy vs Noise')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('hamming_hopfield_noise.png', dpi=150)
    plt.show()
    
    theoretical_capacity = int(0.138 * 784)
    print(f"\nHopfield theoretical capacity for n=784: ~{theoretical_capacity} patterns")
    print(f"We stored 10 patterns → well within capacity")
    
    # ── Summary ────────────────────────────────────────────
    print("\n=== RESULTS SUMMARY ===")
    print(f"K-Means ARI:             {ari_km:.4f}")
    print(f"SOM Quantization Error:  {qe:.4f}")
    print(f"SOM Topographic Error:   {te:.4f}")
    print(f"LVQ1 (1p/c) Accuracy:   {acc_lvq1:.4f}")
    print(f"LVQ1 (5p/c) Accuracy:   {acc_lvq1_5:.4f}")
    print(f"LVQ2.1 Accuracy:        {acc_lvq21:.4f}")


if __name__ == "__main__":
    main()