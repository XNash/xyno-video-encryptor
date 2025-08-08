import cv2
import numpy as np
import pickle

# --- Final, In-Memory, Professional Grade Neural Network ---

def tanh(x):
    return np.tanh(x)

class LeakyReLU:
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, inputs):
        self.inputs = inputs
        return np.where(inputs > 0, inputs, inputs * self.alpha)

    def backward(self, grad_output):
        grad_input = grad_output.copy()
        grad_input[self.inputs <= 0] *= self.alpha
        return grad_input

class Dense:
    def __init__(self, n_inputs, n_outputs, learning_rate=0.001, beta1=0.9, beta2=0.999):
        self.weights = np.random.randn(n_inputs, n_outputs) * np.sqrt(2.0 / n_inputs)
        self.biases = np.zeros((1, n_outputs))
        self.lr, self.beta1, self.beta2, self.epsilon = learning_rate, beta1, beta2, 1e-8
        self.m_w, self.v_w = np.zeros_like(self.weights), np.zeros_like(self.weights)
        self.m_b, self.v_b = np.zeros_like(self.biases), np.zeros_like(self.biases)
        self.t = 0

    def forward(self, inputs):
        self.inputs = inputs
        return np.dot(self.inputs, self.weights) + self.biases

    def backward(self, grad_output):
        self.grad_weights = np.dot(self.inputs.T, grad_output)
        self.grad_biases = np.sum(grad_output, axis=0, keepdims=True)
        return np.dot(grad_output, self.weights.T)

    def update(self, grad_clip_value=1.0):
        np.clip(self.grad_weights, -grad_clip_value, grad_clip_value, out=self.grad_weights)
        np.clip(self.grad_biases, -grad_clip_value, grad_clip_value, out=self.grad_biases)
        self.t += 1
        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * self.grad_weights
        self.v_w = self.beta2 * self.v_w + (1 - self.beta2) * (self.grad_weights**2)
        m_w_hat = self.m_w / (1 - self.beta1**self.t)
        v_w_hat = self.v_w / (1 - self.beta2**self.t)
        self.weights -= self.lr * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * self.grad_biases
        self.v_b = self.beta2 * self.v_b + (1 - self.beta2) * (self.grad_biases**2)
        m_b_hat = self.m_b / (1 - self.beta1**self.t)
        v_b_hat = self.v_b / (1 - self.beta2**self.t)
        self.biases -= self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

class NeuralNetwork:
    def __init__(self):
        self.layers = [
            Dense(128 * 128 * 4, 512),
            LeakyReLU(),
            Dense(512, 256),
            LeakyReLU(),
            Dense(256, 128 * 128 * 3)
        ]

    def train(self, X_train, y_train, epochs, batch_size, status_callback):
        num_samples = X_train.shape[0]
        for epoch in range(epochs):
            epoch_loss = 0
            permutation = np.random.permutation(num_samples)
            X_shuffled, y_shuffled = X_train[permutation], y_train[permutation]
            for i in range(0, num_samples, batch_size):
                X_batch, y_batch = X_shuffled[i:i+batch_size], y_shuffled[i:i+batch_size]
                activations = [X_batch]
                x_temp = X_batch
                for layer in self.layers:
                    x_temp = layer.forward(x_temp)
                    activations.append(x_temp)
                y_pred_raw = activations[-1]
                loss = np.mean((y_pred_raw - y_batch) ** 2)
                epoch_loss += loss
                grad_output = (2 * (y_pred_raw - y_batch) / y_batch.size)
                for j in reversed(range(len(self.layers))):
                    grad_output = self.layers[j].backward(grad_output)
                for layer in self.layers:
                    if isinstance(layer, Dense): layer.update()
            avg_loss = epoch_loss / (num_samples / batch_size)
            status_callback(f"Entraînement Époque {epoch + 1}/{epochs} - Perte: {avg_loss:.6f}")

    def predict(self, x):
        x_flat = x.reshape(1, -1)
        for layer in self.layers:
            x_flat = layer.forward(x_flat)
        return tanh(x_flat).reshape(128, 128, 3)

# --- Video Processing Logic ---

def xor_color(frame, key):
    key_uint8 = np.uint8((key + 1) * 127.5)
    return np.bitwise_xor(frame, key_uint8)

class VideoProcessor:
    def __init__(self):
        self.model = NeuralNetwork()

    def _get_features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fft_complex = np.fft.fft2(gray)
        f_mag, f_phase = np.abs(fft_complex), np.angle(fft_complex)
        r_mag, r_angle = np.gradient(gray)
        features = np.stack((cv2.resize(f_mag, (128,128)), cv2.resize(f_phase, (128,128)), cv2.resize(r_mag, (128,128)), cv2.resize(r_angle, (128,128))), axis=-1)
        max_val = np.max(features)
        return features / max_val if max_val != 0 else features

    def encrypt_video(self, video_path, output_path, key_path, progress_callback, metrics_callback, status_callback):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

        status_callback(f"Phase 1/4: Chargement de {total_frames} images en mémoire...")
        all_frames = [frame for ret, frame in iter(lambda: cap.read(), (False, None))]
        cap.release()
        total_frames = len(all_frames)

        status_callback(f"Phase 2/4: Analyse de {total_frames} images...")
        all_features = [self._get_features(cv2.resize(frame, (128, 128))) for frame in all_frames]
        
        X_train = np.array([f.flatten() for f in all_features])
        y_train = X_train[:, :128*128*3]

        status_callback("Phase 3/4: Entraînement du modèle...")
        self.model.train(X_train, y_train, epochs=10, batch_size=32, status_callback=status_callback)

        status_callback(f"Phase 4/4: Génération des clés et chiffrement...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_enc = cv2.VideoWriter(output_path, fourcc, 20.0, original_size)
        keys = []

        for i in range(total_frames):
            frame = all_frames[i]
            features = all_features[i]
            final_key_128 = self.model.predict(features)
            keys.append(final_key_128)
            
            final_key_fullres = cv2.resize(final_key_128, original_size, interpolation=cv2.INTER_NEAREST)
            encrypted_frame = xor_color(frame, final_key_fullres)
            decrypted_frame = xor_color(encrypted_frame, final_key_fullres)
            out_enc.write(encrypted_frame)
            
            progress_callback(i + 1, total_frames)
            if i % 5 == 0:
                metrics_callback(0, 0, frame, encrypted_frame, decrypted_frame)

        with open(key_path, 'wb') as f: pickle.dump(keys, f)
        out_enc.release()

    def decrypt_video(self, original_video_path, encrypted_path, key_path, output_path, progress_callback, metrics_callback, status_callback):
        status_callback("Déchiffrement de la vidéo...")
        try:
            with open(key_path, 'rb') as f: keys = pickle.load(f)
        except Exception as e:
            raise IOError(f"Impossible de lire ou d'analyser le fichier de clé : {e}")

        cap_enc = cv2.VideoCapture(encrypted_path)
        total_frames = int(cap_enc.get(cv2.CAP_PROP_FRAME_COUNT))
        original_size = (int(cap_enc.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap_enc.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        
        cap_orig = cv2.VideoCapture(original_video_path)
        all_original_frames = [frame for ret, frame in iter(lambda: cap_orig.read(), (False, None))]
        cap_orig.release()

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_dec = cv2.VideoWriter(output_path, fourcc, 20.0, original_size)

        for i in range(total_frames):
            ret, frame_enc = cap_enc.read()
            if not ret: break

            if i < len(keys) and i < len(all_original_frames):
                key_128 = keys[i]
                key_fullres = cv2.resize(key_128, original_size, interpolation=cv2.INTER_NEAREST)
                decrypted_frame = xor_color(frame_enc, key_fullres)
                out_dec.write(decrypted_frame)
                if i % 5 == 0:
                    metrics_callback(0, 0, all_original_frames[i], frame_enc, decrypted_frame)
            progress_callback(i + 1, total_frames)
        
        cap_enc.release()
        out_dec.release()
        status_callback("Déchiffrement Terminé.")

    def calculate_metrics(self, original_frame, processed_frame):
        if np.all(original_frame == 0): return 0,0,0,0,0
        psnr = cv2.PSNR(original_frame, processed_frame)
        ssim = self.calculate_ssim(original_frame, processed_frame)
        entropy = self.calculate_entropy(processed_frame)
        correlation = self.calculate_correlation(original_frame, processed_frame)
        normalized_psnr = min(psnr, 100.0) / 100.0
        vif_approx = (0.5 * ssim) + (0.5 * normalized_psnr)
        return psnr, ssim, entropy, correlation, vif_approx

    def calculate_ssim(self, img1, img2):
        if cv2.PSNR(img1, img2) > 48: return 1.0
        C1, C2 = (0.01 * 255)**2, (0.03 * 255)**2
        img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())
        mu1, mu2 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5], cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
        mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
        sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()

    def calculate_entropy(self, img):
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist /= hist.sum()
        return -np.sum(hist * np.log2(hist + 1e-7))

    def calculate_correlation(self, img1, img2):
        return np.corrcoef(img1.flatten(), img2.flatten())[0, 1]