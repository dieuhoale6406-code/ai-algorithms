from kmeans import elbow, enumerate_splits, kmeans, kmedians, purity

if __name__ == "__main__":
    X = [[0,1], [0,3], [5,0], [5,2]]
    for algorithm in (kmeans, kmedians):
        labels, centers, costs = algorithm(X, 2, initial=[X[0], X[2]], trace=True)
        print(algorithm.__name__, labels, centers, costs)
        print("Purity:", purity(labels, ["A","A","B","B"]))
    print("Elbow:", elbow(X, [1,2,3]))
    print("Exhaustive:", min(enumerate_splits(X)))
