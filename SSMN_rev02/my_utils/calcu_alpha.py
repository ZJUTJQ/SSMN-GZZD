
def Alpha(min_protos_diff, min_protos):
    eps = 1e-8
    if min_protos <= min_protos_diff:
        alpha = 0.19 * min_protos_diff / (min_protos + eps)
    else:
        alpha = 0.19 * min_protos_diff / (min_protos + eps)
        min_protos = min_protos_diff
    return alpha, min_protos
