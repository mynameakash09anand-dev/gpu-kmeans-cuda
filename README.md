🚀 GPU-Accelerated K-Means Clustering (CUDA | C++)



This repository contains a GPU-accelerated implementation of the K-Means clustering algorithm using C++ and NVIDIA CUDA.

The project demonstrates how data-parallel workloads can be efficiently accelerated by offloading compute-intensive tasks from the CPU to the GPU.



This project focuses on practical GPU programming, real-world toolchain configuration, and performance-oriented system design.



🧩 Problem Statement



K-Means clustering is widely used in machine learning and data analysis, but it becomes computationally expensive for large datasets due to repeated distance calculations.



Objective:

Accelerate the most expensive part of K-Means using GPU parallelism, while maintaining correctness and code clarity.



💡 Solution Overview



The project implements two versions of K-Means:



✔ CPU Baseline (C++)



Sequential implementation



Used as a correctness reference



Ensures algorithm validity before GPU optimization



⚡ GPU-Accelerated Version (CUDA)



The cluster-assignment step is parallelized on the GPU



One CUDA thread processes one data point



Distance computations to centroids are executed in parallel



Centroid updates are performed on the CPU for simplicity and stability



This hybrid CPU–GPU approach mirrors how real-world high-performance systems are designed.



⭐ Key Features



GPU-accelerated K-Means clustering using CUDA



Parallel execution with one GPU thread per data point



Clear separation of CPU and GPU responsibilities



Correct host ↔ device memory management



GPU results verified against CPU output



Runs on real NVIDIA GPU hardware (RTX 3050)



Clean, readable, and extensible C++ code



🛠️ Technologies Used



Programming Language: C++



GPU Programming: NVIDIA CUDA



Compiler: nvcc with MSVC (x64)



Hardware: NVIDIA GeForce RTX 3050 (6GB)



Editor / IDE: Visual Studio Code



Operating System: Windows



⚡ Performance Insight (High-Level)

Implementation	Execution Model	Observation

CPU Version	Sequential	Slower as data size increases

GPU Version	Massively parallel	Scales better due to parallel distance computation



Key takeaway:

GPUs are well-suited for data-parallel algorithms like K-Means, where independent computations can run simultaneously.



🧪 Sample Output (GPU Version)

Final Centroids (GPU):

Centroid 0: (45.32, 62.18)

Centroid 1: (78.91, 21.47)



First 10 assignments:

(83, 22) -> Cluster 1

(44, 61) -> Cluster 0

(79, 19) -> Cluster 1

(46, 64) -> Cluster 0

...





GPU results match the CPU baseline, ensuring correctness.



🔧 Build \& Run (Windows)

Prerequisites



NVIDIA GPU with CUDA support



CUDA Toolkit installed



Visual Studio Build Tools (x64)



nvcc available in PATH



Compile CPU Version

g++ kmeans\_cpu.cpp -o kmeans\_cpu

kmeans\_cpu



Compile GPU Version

nvcc --allow-unsupported-compiler kmeans\_gpu.cu -o kmeans\_gpu

kmeans\_gpu





⚠️ CUDA on Windows requires a 64-bit MSVC toolchain.



🧠 What This Project Demonstrates



Practical GPU programming with CUDA



Parallel vs sequential execution models



Host–device memory management



Real-world debugging of CUDA toolchains



Performance-oriented C++ development



🚀 Future Improvements



Move centroid update step fully to the GPU



Introduce shared memory optimizations



Benchmark performance on larger datasets



Add visualization of clustering results



📌 Why This Project Matters



This project goes beyond implementing an algorithm — it demonstrates system-level thinking, GPU acceleration, and real-world debugging skills that are directly relevant to performance-critical software roles.s

