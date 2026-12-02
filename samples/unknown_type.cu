__global__ void k(Foo *p) {
    p[threadIdx.x] = 0;
}
