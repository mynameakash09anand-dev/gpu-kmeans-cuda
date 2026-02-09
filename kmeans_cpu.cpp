#include <iostream>
#include <cmath>
#include <cstdlib>

using namespace std;

const int N = 100;      // number of data points
const int K = 2;        // number of clusters
const int MAX_ITERS = 10;

float data[N][2];        // (x, y)
float centroids[K][2];   // centroid positions
int labels[N];           // cluster assignment

// Euclidean distance
float distance2D(float x1, float y1, float x2, float y2) {
    return sqrt((x1 - x2)*(x1 - x2) + (y1 - y2)*(y1 - y2));
}

int main() {
    // 1️⃣ Generate random data
    for (int i = 0; i < N; i++) {
        data[i][0] = rand() % 100;
        data[i][1] = rand() % 100;
    }

    // 2️⃣ Initialize centroids
    for (int i = 0; i < K; i++) {
        centroids[i][0] = data[i][0];
        centroids[i][1] = data[i][1];
    }

    // 3️⃣ K-Means loop
    for (int iter = 0; iter < MAX_ITERS; iter++) {

        // Assignment step
        for (int i = 0; i < N; i++) {
            float minDist = 1e9;
            int cluster = 0;

            for (int j = 0; j < K; j++) {
                float dist = distance2D(
                    data[i][0], data[i][1],
                    centroids[j][0], centroids[j][1]
                );

                if (dist < minDist) {
                    minDist = dist;
                    cluster = j;
                }
            }
            labels[i] = cluster;
        }

        // Update step
        float sum[K][2] = {0};
        int count[K] = {0};

        for (int i = 0; i < N; i++) {
            int c = labels[i];
            sum[c][0] += data[i][0];
            sum[c][1] += data[i][1];
            count[c]++;
        }

        for (int j = 0; j < K; j++) {
            if (count[j] != 0) {
                centroids[j][0] = sum[j][0] / count[j];
                centroids[j][1] = sum[j][1] / count[j];
            }
        }
    }

    // 4️⃣ Print results
    cout << "Final Centroids:\n";
    for (int i = 0; i < K; i++) {
        cout << "Centroid " << i << ": ("
             << centroids[i][0] << ", "
             << centroids[i][1] << ")\n";
    }

    cout << "\nFirst 10 point assignments:\n";
    for (int i = 0; i < 10; i++) {
        cout << "(" << data[i][0] << ", " << data[i][1]
             << ") -> Cluster " << labels[i] << endl;
    }

    return 0;
}
