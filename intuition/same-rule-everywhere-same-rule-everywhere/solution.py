def blur(row):
    # row: pixel brightnesses, left to right
    # return one value per pixel that has both neighbours
    # (len(row) - 2 of them)
    result = []
    for i in range(1,len(row)-1) :
        avg = (row[i-1] + row[i+1] + row[i])/3
        result.append(avg)
    return result
