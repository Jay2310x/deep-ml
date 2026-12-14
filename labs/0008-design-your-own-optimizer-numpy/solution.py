import numpy as np

def optimizer_step(param, grad, state, lr):
    """
    Update a parameter using the Adam optimizer.
    """
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    # Initialize state on the first call for this parameter
    if 't' not in state:
        state['t'] = 0
        state['m'] = np.zeros_like(param)
        state['v'] = np.zeros_like(param)

    state['t'] += 1
    t = state['t']

    # Update biased first (mean) and second (variance) moment estimates
    state['m'] = beta1 * state['m'] + (1 - beta1) * grad
    state['v'] = beta2 * state['v'] + (1 - beta2) * (grad ** 2)

    # Bias correction
    m_hat = state['m'] / (1 - beta1 ** t)
    v_hat = state['v'] / (1 - beta2 ** t)

    # Parameter update
    new_param = param - lr * m_hat / (np.sqrt(v_hat) + eps)

    return new_param, state