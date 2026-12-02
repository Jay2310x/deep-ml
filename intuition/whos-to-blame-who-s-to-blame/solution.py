def effect(paths):
    total = 0
    for path in paths:
        path_effect = 1
        for rate in path:
            path_effect *= rate
        total += path_effect
    return total