#include <iostream>
#include <cmath>
#include <cuda_runtime.h>

using namespace std;

const int N = 100;
const int K = 2;
const int MAX_ITERS = 10;

// GPU kernel: assign clusters
__global__ void assign_clusters(
    float* data,
    float* centroids,
    int* labels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float minDist = 1e9;
    int cluster = 0;

    for (int j = 0; j < K; j++) {
        float dx = data[2 * idx]     - centroids[2 * j];
        float dy = data[2 * idx + 1] - centroids[2 * j + 1];
        float dist = dx * dx + dy * dy;

        if (dist < minDist) {
            minDist = dist;
            cluster = j;
        }
    }
    labels[idx] = cluster;
}

int main() {
    // Host data
    float h_data[2 * N];
    float h_centroids[2 * K];
    int   h_labels[N];

    // Initialize random data
    for (int i = 0; i < N; i++) {
        h_data[2 * i]     = rand() % 100;
        h_data[2 * i + 1] = rand() % 100;
    }

    // Initial centroids
    for (int i = 0; i < K; i++) {
        h_centroids[2 * i]     = h_data[2 * i];
        h_centroids[2 * i + 1] = h_data[2 * i + 1];
    }

    // Device memory
    float* d_data;
    float* d_centroids;
    int*   d_labels;

    cudaMalloc(&d_data, 2 * N * sizeof(float));
    cudaMalloc(&d_centroids, 2 * K * sizeof(float));
    cudaMalloc(&d_labels, N * sizeof(int));

    cudaMemcpy(d_data, h_data, 2 * N * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;

    // K-Means loop
    for (int iter = 0; iter < MAX_ITERS; iter++) {

        cudaMemcpy(d_centroids, h_centroids,
                   2 * K * sizeof(float), cudaMemcpyHostToDevice);

        assign_clusters<<<blocks, threads>>>(
            d_data, d_centroids, d_labels
        );

        cudaMemcpy(h_labels, d_labels,
                   N * sizeof(int), cudaMemcpyDeviceToHost);

        // Update centroids on CPU
        float sum[K][2] = {0};
        int count[K] = {0};

        for (int i = 0; i < N; i++) {
            int c = h_labels[i];
            sum[c][0] += h_data[2 * i];
            sum[c][1] += h_data[2 * i + 1];
            count[c]++;
        }

        for (int j = 0; j < K; j++) {
            if (count[j] != 0) {
                h_centroids[2 * j]     = sum[j][0] / count[j];
                h_centroids[2 * j + 1] = sum[j][1] / count[j];
            }
        }
    }

    // Output results
    cout << "Final Centroids (GPU):\n";
    for (int i = 0; i < K; i++) {
        cout << "Centroid " << i << ": ("
             << h_centroids[2 * i] << ", "
             << h_centroids[2 * i + 1] << ")\n";
    }

    cout << "\nFirst 10 assignments:\n";
    for (int i = 0; i < 10; i++) {
        cout << "(" << h_data[2 * i] << ", "
             << h_data[2 * i + 1]
             << ") -> Cluster " << h_labels[i] << endl;
    }

    cudaFree(d_data);
    cudaFree(d_centroids);
    cudaFree(d_labels);

    return 0;
}
