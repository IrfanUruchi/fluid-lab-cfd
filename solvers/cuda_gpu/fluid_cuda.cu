#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                  << " -> " << cudaGetErrorString(err) << std::endl; \
        std::exit(1); \
    } \
} while (0)

__host__ __device__ inline int idx2(int i, int j, int n) {

    return j * n + i;
}

__host__ __device__ inline float clampf_local(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ float vortex_value(int i, int j, int n, float cx, float cy, float sigma) {
    float x = float(i) - cx * float(n);
    float y = float(j) - cy * float(n);
    float sx = sigma * float(n);
    return expf(-(x * x + y * y) / (2.0f * sx * sx));
}

__device__ float body_x_cuda(int t) {
    float p = fminf(float(t) / 1850.0f, 1.0f);
    float s = p * p * (3.0f - 2.0f * p);
    return 0.11f + 0.74f * s;
}

__device__ float solid_mask_cuda(int i, int j, int n, int t) {
    float x = float(i) / float(n - 1);
    float y = float(j) / float(n - 1);
    float cx = body_x_cuda(t);
    float cy = 0.50f;

    float dx = (x - cx) / 0.058f;
    float dy = (y - cy) / 0.026f;
    float fuselage = expf(-(dx * dx + dy * dy));

    float wing1 = expf(-((powf((x - (cx - 0.018f)) / 0.040f, 2.0f)) +
                         (powf((y - (cy + 0.040f)) / 0.014f, 2.0f))));
    float wing2 = expf(-((powf((x - (cx - 0.018f)) / 0.040f, 2.0f)) +
                         (powf((y - (cy - 0.040f)) / 0.014f, 2.0f))));

    return fminf(1.0f, fuselage + 0.65f * wing1 + 0.65f * wing2);
}

__device__ float body_force_cuda(int i, int j, int n, int t, float core) {
    float x = float(i) / float(n - 1);
    float y = float(j) / float(n - 1);
    float cx = body_x_cuda(t);
    float cy = 0.50f;
    float alt = sinf(0.050f * float(t));
    float ramp = fminf(float(t) / 300.0f, 1.0f);

    float nose = expf(-(((x - (cx + 0.050f)) * (x - (cx + 0.050f))) + ((y - cy) * (y - cy))) / (2.0f * 0.018f * 0.018f));
    float bow = expf(-(((x - (cx + 0.075f)) * (x - (cx + 0.075f))) + ((y - cy) * (y - cy))) / (2.0f * 0.040f * 0.040f));
    float top_vortex = expf(-(((x - (cx - 0.040f)) * (x - (cx - 0.040f))) + ((y - (cy + 0.057f)) * (y - (cy + 0.057f)))) / (2.0f * 0.020f * 0.020f));
    float bottom_vortex = expf(-(((x - (cx - 0.040f)) * (x - (cx - 0.040f))) + ((y - (cy - 0.057f)) * (y - (cy - 0.057f)))) / (2.0f * 0.020f * 0.020f));

    float wake_top = expf(-(((x - (cx - 0.145f)) * (x - (cx - 0.145f))) + ((y - (cy + 0.047f + 0.012f * alt)) * (y - (cy + 0.047f + 0.012f * alt)))) / (2.0f * 0.040f * 0.040f));
    float wake_bottom = expf(-(((x - (cx - 0.145f)) * (x - (cx - 0.145f))) + ((y - (cy - 0.047f + 0.012f * alt)) * (y - (cy - 0.047f + 0.012f * alt)))) / (2.0f * 0.040f * 0.040f));
    float wake_center = expf(-(((x - (cx - 0.240f)) * (x - (cx - 0.240f))) + ((y - cy) * (y - cy))) / (2.0f * 0.080f * 0.080f));

    float shear_top = expf(-(powf((x - (cx - 0.210f)) / 0.180f, 2.0f) + powf((y - (cy + 0.060f)) / 0.026f, 2.0f)));
    float shear_bottom = expf(-(powf((x - (cx - 0.210f)) / 0.180f, 2.0f) + powf((y - (cy - 0.060f)) / 0.026f, 2.0f)));
    float exhaust = expf(-(powf((x - (cx - 0.075f)) / 0.030f, 2.0f) + powf((y - cy) / 0.018f, 2.0f)));

    return ramp * (
          160.0f * (bottom_vortex - top_vortex)
        +  90.0f * alt * (wake_bottom - wake_top)
        +  55.0f * (shear_bottom - shear_top)
        -  60.0f * wake_center
        +  80.0f * nose -  40.0f * bow
        -  55.0f * exhaust
        -  50.0f * core
    );
}

__global__ void init_kernel(float *omega, float *omega_new, float *psi, float *psi_new, float *ux, float *uy, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n) return;

    int id = idx2(i, j, n);
    float val = 0.0f;

    if (i > 0 && i < n - 1 && j > 0 && j < n - 1) {
        val += 1.2f * vortex_value(i, j, n, 0.18f, 0.42f, 0.070f);
        val -= 1.2f * vortex_value(i, j, n, 0.18f, 0.58f, 0.070f);
    }

    omega[id] = val;
    omega_new[id] = 0.0f;
    psi[id] = 0.0f;
    psi_new[id] = 0.0f;
    ux[id] = 0.0f;
    uy[id] = 0.0f;
}

__global__ void poisson_kernel(const float *psi, float *psi_new, const float *omega, int n, float h2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i <= 0 || i >= n - 1 || j <= 0 || j >= n - 1) return;

    int id = idx2(i, j, n);
    psi_new[id] = 0.25f * (
        psi[idx2(i + 1, j, n)] + psi[idx2(i - 1, j, n)] +
        psi[idx2(i, j + 1, n)] + psi[idx2(i, j - 1, n)] +
        h2 * omega[id]
    );
}

__global__ void velocity_kernel(const float *psi, float *ux, float *uy, int n, float inv_2h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i <= 0 || i >= n - 1 || j <= 0 || j >= n - 1) return;

    int id = idx2(i, j, n);
    ux[id] = (psi[idx2(i, j + 1, n)] - psi[idx2(i, j - 1, n)]) * inv_2h;
    uy[id] = -(psi[idx2(i + 1, j, n)] - psi[idx2(i - 1, j, n)]) * inv_2h;
}

__global__ void update_kernel(const float *omega, float *omega_new, const float *ux, const float *uy,
                              int n, int t, float dt, float nu, float inv_h, float inv_h2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i <= 0 || i >= n - 1 || j <= 0 || j >= n - 1) return;

    int id = idx2(i, j, n);
    float u = ux[id];
    float v = uy[id];

    float dwdx = (u >= 0.0f)
        ? (omega[id] - omega[idx2(i - 1, j, n)]) * inv_h
        : (omega[idx2(i + 1, j, n)] - omega[id]) * inv_h;

    float dwdy = (v >= 0.0f)
        ? (omega[id] - omega[idx2(i, j - 1, n)]) * inv_h
        : (omega[idx2(i, j + 1, n)] - omega[id]) * inv_h;

    float lap = (omega[idx2(i + 1, j, n)] + omega[idx2(i - 1, j, n)] +
                 omega[idx2(i, j + 1, n)] + omega[idx2(i, j - 1, n)] - 4.0f * omega[id]) * inv_h2;

    float mask = solid_mask_cuda(i, j, n, t);
    float force = body_force_cuda(i, j, n, t, mask);

    float val = omega[id] - dt * u * dwdx - dt * v * dwdy + dt * nu * lap + dt * force;
    val *= (1.0f - 0.75f * mask);
    omega_new[id] = clampf_local(val, -9.0f, 9.0f);
}

__global__ void clear_boundary_kernel(float *field, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    field[idx2(q, 0, n)] = 0.0f;
    field[idx2(q, n - 1, n)] = 0.0f;
    field[idx2(0, q, n)] = 0.0f;
    field[idx2(n - 1, q, n)] = 0.0f;
}

int main(int argc, char **argv) {
    int n = 300;
    int steps = 500;

    if (argc > 1) n = std::atoi(argv[1]);
    if (argc > 2) steps = std::atoi(argv[2]);

    if (n < 32) {
        std::cerr << "Grid size must be at least 32" << std::endl;
        return 1;
    }

    int poisson_iters = 55;
    float nu = 0.0060f;
    float h = 1.0f / float(n - 1);
    float h2 = h * h;
    float inv_h = 1.0f / h;
    float inv_2h = 0.5f / h;
    float inv_h2 = 1.0f / h2;
    float dt = 0.08f * h2 / nu;

    if (n <= 360 && steps <= 1800) poisson_iters = 38;
    if (n >= 720) poisson_iters = 42;

    size_t bytes = size_t(n) * size_t(n) * sizeof(float);

    float *omega = nullptr, *omega_new = nullptr, *psi = nullptr, *psi_new = nullptr, *ux = nullptr, *uy = nullptr;
    CUDA_CHECK(cudaMalloc(&omega, bytes));
    CUDA_CHECK(cudaMalloc(&omega_new, bytes));
    CUDA_CHECK(cudaMalloc(&psi, bytes));
    CUDA_CHECK(cudaMalloc(&psi_new, bytes));
    CUDA_CHECK(cudaMalloc(&ux, bytes));
    CUDA_CHECK(cudaMalloc(&uy, bytes));

    dim3 block(32, 8);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    init_kernel<<<grid, block>>>(omega, omega_new, psi, psi_new, ux, uy, n);
    clear_boundary_kernel<<<(n + 255) / 256, 256>>>(omega, n);
    clear_boundary_kernel<<<(n + 255) / 256, 256>>>(omega_new, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    for (int t = 1; t <= steps; ++t) {
        for (int k = 0; k < poisson_iters; ++k) {
            poisson_kernel<<<grid, block>>>(psi, psi_new, omega, n, h2);
            std::swap(psi, psi_new);
        }

        velocity_kernel<<<grid, block>>>(psi, ux, uy, n, inv_2h);
        update_kernel<<<grid, block>>>(omega, omega_new, ux, uy, n, t, dt, nu, inv_h, inv_h2);
        clear_boundary_kernel<<<(n + 255) / 256, 256>>>(omega_new, n);
        std::swap(omega, omega_new);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    std::vector<float> host(size_t(n) * size_t(n));
    CUDA_CHECK(cudaMemcpy(host.data(), omega, bytes, cudaMemcpyDeviceToHost));

    std::ofstream out("output.dat");
    out << std::setprecision(7);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            out << host[idx2(i, j, n)];
            if (i + 1 < n) out << ' ';
        }
        out << '\n';
    }
    out.close();

    std::cout << "TIME: " << milliseconds / 1000.0f << std::endl;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(omega));
    CUDA_CHECK(cudaFree(omega_new));
    CUDA_CHECK(cudaFree(psi));
    CUDA_CHECK(cudaFree(psi_new));
    CUDA_CHECK(cudaFree(ux));
    CUDA_CHECK(cudaFree(uy));

    return 0;
}