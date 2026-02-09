#include <iostream>
#include <cuda_runtime.h>

int main() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    if (err != cudaSuccess || deviceCount == 0) {
        std::cout << "No CUDA devices found\n";
        return 0;
    }

    std::cout << "CUDA Devices Found: " << deviceCount << "\n\n";

    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        std::cout << "Device " << i << ":\n";
        std::cout << "  Name: " << prop.name << "\n";
        std::cout << "  Compute Capability: "
                  << prop.major << "." << prop.minor << "\n";
        std::cout << "  Global Memory: "
                  << prop.totalGlobalMem / (1024.0 * 1024 * 1024)
                  << " GB\n";
    }

    std::cout << "\nCUDA device access: PASS\n";
    return 0;
}
