#ifdef USE_DOUBLE
typedef double real;
#else
typedef float real;
#endif

#if defined(FAST)
__global__ void k(real *p) { p[0] = 1.0f }   // error only when FAST is defined
#else
__global__ void k(real *p) { p[0] = 2.0f; }
#endif
