def merge_once(tokens):
    if len(tokens) < 2:
        return list(tokens)
    counts, last = {}, {}
    for i in range(len(tokens) - 1):
        p = (tokens[i], tokens[i + 1])
        if i > last.get(p, -1):
            counts[p] = counts.get(p, 0) + 1
            last[p] = i + 1
    best = max(counts, key=counts.get)
    out, i = [], 0
    while i < len(tokens):
        hit = tuple(tokens[i:i + 2]) == best
        out.append("".join(best) if hit else tokens[i])
        i += 1 + hit
    return out