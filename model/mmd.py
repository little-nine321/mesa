import torch

EPS = 1e-12


def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = source.size(0) + target.size(0)
    total = torch.cat([source, target], dim=0)

    sq = (total * total).sum(dim=1, keepdim=True)
    L2_distance = sq + sq.t() - 2.0 * (total @ total.t())
    L2_distance = L2_distance.clamp_min(0.0)

    if fix_sigma is not None:
        bandwidth = torch.as_tensor(fix_sigma, device=total.device, dtype=total.dtype)
    else:
        bandwidth = (L2_distance.detach().sum() + 1e-6) / (n_samples * n_samples - n_samples)

    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))

    K = 0.0
    for i in range(kernel_num):
        bw = bandwidth * (kernel_mul ** i)
        K = K + torch.exp(-L2_distance / bw)
    return K


def MMD_weighted_source_global(
    source_feat, target_feat,
    source_y, source_lw,
    kernel_mul=2.0, kernel_num=5, fix_sigma=None
):
    """
    Global MMD alignment with source-side class reweighting.

    Source weights: w_s[i] = source_lw[y_i], then normalized to sum to 1.
    Target weights: uniform 1/n_t.

    Returns scalar loss = w_s^T K_ss w_s + w_t^T K_tt w_t - 2 w_s^T K_st w_t.
    """
    n_s = source_feat.size(0)
    n_t = target_feat.size(0)

    if n_s == 0 or n_t == 0:
        return source_feat.new_tensor(0.0)

    K = guassian_kernel(source_feat, target_feat,
                        kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    K_ss = K[:n_s, :n_s]
    K_tt = K[n_s:, n_s:]
    K_st = K[:n_s, n_s:]

    device = K.device
    dtype = K.dtype

    source_y = source_y.long().to(device)
    source_lw = source_lw.to(device).float()

    w_s = source_lw.gather(0, source_y).clamp_min(EPS)
    w_s = w_s / w_s.sum().clamp_min(EPS)
    w_s = w_s.to(dtype)

    w_t = torch.full((n_t,), 1.0 / n_t, device=device, dtype=dtype)

    term_ss = w_s @ (K_ss @ w_s)
    term_tt = w_t @ (K_tt @ w_t)
    term_st = w_s @ (K_st @ w_t)

    return term_ss + term_tt - 2.0 * term_st


def MMD_classwise_global(
    source_feat, target_feat,
    source_y, target_softmax, high_conf_mask,
    kernel_mul=2.0, kernel_num=5, fix_sigma=None
):
    """
    Class-wise global MMD with target-side high-confidence masking.

    For each class k:
      - Source weight: uniform over nodes with label k.
      - Target weight: uniform over high-confidence nodes predicted as k.

    Returns average intra-class MMD across valid classes.
    """
    n_s = source_feat.size(0)
    n_t = target_feat.size(0)

    if n_s == 0 or n_t == 0:
        return source_feat.new_tensor(0.0)

    device = source_feat.device
    source_y = source_y.long().to(device)
    target_softmax = target_softmax.to(device)
    high_conf_mask = high_conf_mask.to(device)

    C = target_softmax.size(1)

    K = guassian_kernel(source_feat, target_feat,
                        kernel_mul=kernel_mul, kernel_num=kernel_num, fix_sigma=fix_sigma)
    K_ss = K[:n_s, :n_s]
    K_tt = K[n_s:, n_s:]
    K_st = K[:n_s, n_s:]
    dtype = K.dtype

    target_pred = target_softmax.argmax(dim=1)

    valid_classes = []
    source_weights = [None] * C
    target_weights = [None] * C

    for k in range(C):
        u_s = (source_y == k).to(torch.float32)
        u_t = ((target_pred == k) & high_conf_mask).to(torch.float32)

        if u_s.sum() < EPS or u_t.sum() < EPS:
            continue

        source_weights[k] = (u_s / u_s.sum()).to(dtype)
        target_weights[k] = (u_t / u_t.sum()).to(dtype)
        valid_classes.append(k)

    if len(valid_classes) == 0:
        return K.new_tensor(0.0)

    loss = K.new_tensor(0.0)
    for k in valid_classes:
        w_s = source_weights[k]
        w_t = target_weights[k]
        mmd_k = w_s @ (K_ss @ w_s) + w_t @ (K_tt @ w_t) - 2.0 * (w_s @ (K_st @ w_t))
        loss = loss + mmd_k

    return loss / float(len(valid_classes))
