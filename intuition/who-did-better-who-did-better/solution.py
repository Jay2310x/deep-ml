def standout(score, class_scores):
    mean = sum(class_scores) / len(class_scores)
    spread = (sum((x - mean) ** 2 for x in class_scores) / len(class_scores)) ** 0.5
    if spread == 0:
        return 0
    return (score - mean) / spread