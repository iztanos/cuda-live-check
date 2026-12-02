#include "bad.h"

__global__ void k(int *p) { p[0] = answer(); }
