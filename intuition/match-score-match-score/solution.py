def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    total=0
    for t, m in zip(taste , movie):
        total += t*m
    return total
    

