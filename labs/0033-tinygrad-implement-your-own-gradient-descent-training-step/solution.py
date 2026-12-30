from tinygrad import Tensor
from tinygrad.nn.state import get_parameters


def train_step(model, x_batch, y_batch, lr):
    params = get_parameters(model)

    # 1. Enable gradients on requires_grad=None params and zero old gradients
    for p in params:
        if p.requires_grad is None:
            p.requires_grad = True
        p.grad = None

    # 2. Forward pass
    logits = model(x_batch)

    # 3. Compute loss
    loss = logits.sparse_categorical_crossentropy(y_batch)

    # 4. Backward pass
    loss.backward()

    # 5. Manual SGD update
    for p in params:
        if p.grad is not None:
            p.assign(p.detach() - lr * p.grad)

    # 6. Realize loss and updated parameters together, then return scalar loss
    Tensor.realize(loss, *params)
    return loss.item()