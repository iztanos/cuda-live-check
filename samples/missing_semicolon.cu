__global__ void k(int *p) {
    int x = 1
    p[threadIdx.x] = x;
}
