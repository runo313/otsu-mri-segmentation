"""
Otsu's threshold selection method, computed directly from the gray-level histogram.

Reference: N. Otsu, "A Threshold Selection Method from Gray-Level Histograms",
IEEE Trans. Systems, Man, and Cybernetics, SMC-9(1), pp. 62-66, 1979.
"""

import numpy as np

class OtsuThreshold:
    """
    Otsu's method (Otsu, 1979): a two-class global threshold for an 8-bit
    grayscale image, computed from the gray-level histogram.

    Otsu's method splits the gray levels at a threshold k into two classes and
    picks the k that makes the classes as separated as possible.

        C0 = levels 0..k (background)
        C1 = levels k+1..255 (object)

    Level k itself goes to C0, so the final mask is image > k*. The paper
    numbers levels 1..L; here they are 0..255, which only shifts the labels.

    Steps of Otsu's method
    ----------------------
    1. Histogram to probabilities (Eq. 1)
        p_i = n_i / N, sum of p_i = 1

    2. Cumulative moments for every k (Eqs. 6-8)
           omega(k) = sum_{i=0..k} p_i  fraction of pixels in C0
           mu(k) = sum_{i=0..k} i * p_i first-order cumulative moment
           mu_T = mu(255) mean gray level of the image

    3. Total variance, the same for every k (Eq. 15)
           sigma_T^2 = sum_i (i - mu_T)^2 * p_i

    4. Between-class variance for every k (Eq. 18)
           sigma_B^2(k) = [mu_T * omega(k) - mu(k)]^2 / (omega(k) * (1 - omega(k)))
       Only defined where both classes are non-empty, 0 < omega(k) < 1
       (the paper's range S*). Outside it sigma_B^2 is set to 0.

    5. Optimal threshold and separability (Eqs. 17, 19)
           k*   = argmax_k sigma_B^2(k)
           eta* = sigma_B^2(k*) / sigma_T^2, 0 <= eta* <= 1

    6. Class statistics at k* (Eqs. 2-5)
           omega_0 = omega(k*)   omega_1 = 1 - omega_0
           mu_0    = mu(k*) / omega_0  mu_1 = (mu_T - mu(k*)) / omega_1

    Attributes (set by fit)
    -----------------------
    counts    n_i, number of pixels at each gray level
    p         p_i, probability of each gray level
    omega     omega(k) for k = 0..255
    mu        mu(k) for k = 0..255
    mu_T      mean gray level of the whole image
    sigma_T2  total variance sigma_T^2
    sigma_B2  between-class variance sigma_B^2(k) for k = 0..255
    valid     True where 0 < omega(k) < 1 (the range S*)
    k_star    optimal threshold k*
    eta       separability eta* of the optimal split
    """

    def __init__(self, n_levels=256):
        self.n_levels = n_levels
        self.levels = np.arange(n_levels)

        self.counts = None
        self.p = None
        self.omega = None
        self.mu = None
        self.mu_T = None
        self.sigma_T2 = None
        self.sigma_B2 = None
        self.valid = None
        self.k_star = None
        self.eta = None

    @staticmethod
    def _check_image(image):
        image = np.asarray(image)
        if image.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}")
        if image.dtype != np.uint8:
            raise TypeError(f"Expected a uint8 image, got {image.dtype}")
        return image

    def histogram_probabilities(self, image):
        """
        Step 1: p_i = n_i / N for every gray level i.

        bincount with minlength keeps one bin per level, including empty ones.
        """
        image = self._check_image(image)
        self.counts = np.bincount(image.ravel(), minlength=self.n_levels)
        self.p = self.counts / image.size
        if not np.isclose(self.p.sum(), 1.0):
            raise RuntimeError("Probabilities do not sum to 1")
        return self.p

    def fit(self, image):
        """
        Steps 1-5: find k* and eta* for the given image.

        omega(k) and mu(k) are cumulative sums, so sigma_B^2 is computed for
        all 256 thresholds at once without a loop.
        """
        p = self.histogram_probabilities(image)
        i = self.levels

        self.omega = np.cumsum(p)
        self.mu = np.cumsum(i * p)
        self.mu_T = self.mu[-1]

        self.sigma_T2 = np.sum((i - self.mu_T) ** 2 * p)
        if self.sigma_T2 == 0:
            raise ValueError("Constant image, there is nothing to separate")

        # Exclude k where one class is empty. The small tolerance stops
        # omega(k) = 0.9999999999 (rounding) from being treated as valid.
        tol = 1e-12
        self.valid = (self.omega > tol) & (self.omega < 1 - tol)

        numerator = (self.mu_T * self.omega - self.mu) ** 2
        denominator = self.omega * (1 - self.omega)
        self.sigma_B2 = np.zeros(self.n_levels)
        self.sigma_B2[self.valid] = numerator[self.valid] / denominator[self.valid]

        # If several k share the maximum, argmax keeps the first one.
        self.k_star = int(np.argmax(self.sigma_B2))
        self.eta = float(self.sigma_B2[self.k_star] / self.sigma_T2)
        return self

    def transform(self, image):
        """Binary mask: True where the pixel is in C1 (image > k*)."""
        self._require_fitted()
        image = self._check_image(image)
        return image > self.k_star

    def fit_transform(self, image):
        return self.fit(image).transform(image)

    def class_stats(self):
        """Step 6: class probabilities (area fractions) and class means at k*."""
        self._require_fitted()
        omega_0 = self.omega[self.k_star]
        omega_1 = 1 - omega_0
        mu_0 = self.mu[self.k_star] / omega_0
        mu_1 = (self.mu_T - self.mu[self.k_star]) / omega_1
        return {"omega_0": float(omega_0), "omega_1": float(omega_1),
                "mu_0": float(mu_0), "mu_1": float(mu_1)}

    def summary(self):
        """k*, eta*, the variances and the class statistics in one dict."""
        self._require_fitted()
        return {"k_star": self.k_star,
                "eta": self.eta,
                "sigma_B2_max": float(self.sigma_B2[self.k_star]),
                "sigma_T2": float(self.sigma_T2),
                "mu_T": float(self.mu_T),
                **self.class_stats()}

    def _require_fitted(self):
        if self.k_star is None:
            raise RuntimeError("Call fit(image) first")