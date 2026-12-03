def typical(values):
    # values: a list of numbers
    # return one number that stands for the whole list
    sum=0
    total=len(values)
    for value in values:
        sum+=value
    return sum/total


