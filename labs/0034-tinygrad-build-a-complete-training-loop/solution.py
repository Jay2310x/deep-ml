import numpy as np
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    opt = Adam(get_parameters(model), lr=lr)
    history = []

    # Normalize inputs so they work whether passed as NumPy arrays or Tinygrad Tensors
    X_train_np = X_train.numpy() if isinstance(X_train, Tensor) else np.asarray(X_train)
    y_train_np = y_train.numpy() if isinstance(y_train, Tensor) else np.asarray(y_train)
    X_val_t = X_val if isinstance(X_val, Tensor) else Tensor(X_val)
    y_val_t = y_val if isinstance(y_val, Tensor) else Tensor(y_val)

    n_samples = X_train_np.shape[0]

    for epoch in range(epochs):
        Tensor.training = True
        perm = np.random.permutation(n_samples)
        X_shuf = X_train_np[perm]
        y_shuf = y_train_np[perm]

        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            x_batch = Tensor(X_shuf[start:end])
            y_batch = Tensor(y_shuf[start:end])

            opt.zero_grad()
            out = model(x_batch)
            loss = out.sparse_categorical_crossentropy(y_batch)
            loss.backward()
            opt.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches

        # Validation
        Tensor.training = False
        val_out = model(X_val_t)
        val_loss = val_out.sparse_categorical_crossentropy(y_val_t).item()
        val_preds = val_out.argmax(axis=1)
        val_accuracy = (val_preds == y_val_t).mean().item()

        history.append({
            'epoch': epoch + 1,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'val_accuracy': float(val_accuracy),
        })

    return history