#include <CL/cl.h>

int main(void) {
    cl_uint platforms = 0;
    cl_int err = clGetPlatformIDs(0, 0, &platforms);

    if (err != CL_SUCCESS || platforms == 0) {
        return 1;
    }
    return 0;
}
