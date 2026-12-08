from kmeans import kmeans

if __name__ == "__main__":
    X = [[0, 1], [0, 3], [5, 0], [5, 2]]
    centers = [[0, 1], [5, 0]]
    labels, centers, history = kmeans(X, 2, centers)
    print("Labels:", labels)
    print("Centers:", centers)
    print("Cost per iteration:", history)
