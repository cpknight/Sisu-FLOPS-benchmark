#define CL_TARGET_OPENCL_VERSION 120

#include "bench.h"

#include <CL/cl.h>
#include <stdlib.h>

const char *kernel_source =
    "__kernel void flops_kernel(__global float *results, const int steps) {\n"
    "    int gid = get_global_id(0);\n"
    "    float scale = 0.999999f;\n"
    "    float gap = 1.0f - scale;\n"
    "    float s0 = 1.0f, s1 = 1.1f, s2 = 1.2f, s3 = 1.3f;\n"
    "    float s4 = 1.4f, s5 = 1.5f, s6 = 1.6f, s7 = 1.7f;\n"
    "    for (int i = 0; i < steps; i++) {\n"
    "        s0 = fma(s0, scale, 1.0f * gap);\n"
    "        s1 = fma(s1, scale, 1.1f * gap);\n"
    "        s2 = fma(s2, scale, 1.2f * gap);\n"
    "        s3 = fma(s3, scale, 1.3f * gap);\n"
    "        s4 = fma(s4, scale, 1.4f * gap);\n"
    "        s5 = fma(s5, scale, 1.5f * gap);\n"
    "        s6 = fma(s6, scale, 1.6f * gap);\n"
    "        s7 = fma(s7, scale, 1.7f * gap);\n"
    "    }\n"
    "    results[gid] = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;\n"
    "}\n";

static int fail(const char *what, cl_int err) {
    fprintf(stderr, "%s: %d\n", what, err);
    return 1;
}

int main(void) {
    cl_platform_id *platforms = NULL;
    cl_platform_id platform = NULL;
    cl_device_id device = NULL;
    cl_context context = NULL;
    cl_command_queue queue = NULL;
    cl_program program = NULL;
    cl_kernel kernel = NULL;
    cl_mem buffer = NULL;
    cl_uint platform_count = 0;
    cl_int err = CL_SUCCESS;
    int is_gpu = 0;
    int found = 0;
    char vendor[256] = "unknown";
    char device_name[256] = "unknown";
    cl_uint compute_units = 0;
    size_t global_work_size;
    const int steps = 200000;
    const double flops_per_step = 8.0 * 2.0;
    float sample = 0.0f;
    double start;
    double elapsed;
    double total_flops;
    int rc = 1;

    err = clGetPlatformIDs(0, NULL, &platform_count);
    if (err != CL_SUCCESS || platform_count == 0) {
        return fail("No OpenCL platform", err);
    }

    platforms = calloc(platform_count, sizeof(*platforms));
    if (!platforms) {
        return fail("Out of memory", CL_OUT_OF_HOST_MEMORY);
    }
    err = clGetPlatformIDs(platform_count, platforms, NULL);
    if (err != CL_SUCCESS) {
        free(platforms);
        return fail("Error listing OpenCL platforms", err);
    }

    for (cl_uint i = 0; i < platform_count && !found; i++) {
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &device, NULL);
        if (err == CL_SUCCESS) {
            platform = platforms[i];
            is_gpu = 1;
            found = 1;
        }
    }
    if (!found) {
        for (cl_uint i = 0; i < platform_count && !found; i++) {
            err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_CPU, 1, &device, NULL);
            if (err == CL_SUCCESS) {
                platform = platforms[i];
                is_gpu = 0;
                found = 1;
            }
        }
    }
    if (!found) {
        free(platforms);
        fprintf(stderr, "No OpenCL GPU or CPU device\n");
        return 1;
    }

    clGetPlatformInfo(platform, CL_PLATFORM_VENDOR, sizeof vendor, vendor, NULL);
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof device_name, device_name, NULL);
    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof compute_units, &compute_units, NULL);
    if (compute_units == 0) {
        compute_units = 1;
    }

    printf("=== OpenCL FLOPS Benchmark ===\n");
    printf("Device kind: %s\n", is_gpu ? "GPU" : "CPU");
    printf("Platform vendor: %s\n", vendor);
    printf("Device: %s\n", device_name);
    printf("Compute units: %u\n", compute_units);
    printf("Precision: fp32\n");

    context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        free(platforms);
        return fail("Error creating context", err);
    }
    queue = clCreateCommandQueue(context, device, 0, &err);
    if (err != CL_SUCCESS) {
        fail("Error creating command queue", err);
        goto cleanup;
    }

    program = clCreateProgramWithSource(context, 1, &kernel_source, NULL, &err);
    if (err != CL_SUCCESS) {
        fail("Error creating program", err);
        goto cleanup;
    }
    err = clBuildProgram(program, 1, &device, "-cl-fast-relaxed-math", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        if (log_size > 0) {
            char *log = malloc(log_size);
            if (log) {
                clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
                fprintf(stderr, "Build log: %s\n", log);
                free(log);
            }
        }
        fail("Error building program", err);
        goto cleanup;
    }

    kernel = clCreateKernel(program, "flops_kernel", &err);
    if (err != CL_SUCCESS) {
        fail("Error creating kernel", err);
        goto cleanup;
    }

    global_work_size = (size_t)compute_units * 256;
    buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(float) * global_work_size, NULL, &err);
    if (err != CL_SUCCESS) {
        fail("Error creating buffer", err);
        goto cleanup;
    }
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &buffer);
    if (err != CL_SUCCESS) {
        fail("Error setting buffer argument", err);
        goto cleanup;
    }
    err = clSetKernelArg(kernel, 1, sizeof(int), &steps);
    if (err != CL_SUCCESS) {
        fail("Error setting step count", err);
        goto cleanup;
    }

    start = bench_now();
    err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global_work_size, NULL, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fail("Error executing kernel", err);
        goto cleanup;
    }
    err = clFinish(queue);
    if (err != CL_SUCCESS) {
        fail("Error waiting for kernel", err);
        goto cleanup;
    }
    elapsed = bench_now() - start;

    err = clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, sizeof(sample), &sample, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fail("Error reading result", err);
        goto cleanup;
    }

    total_flops = (double)global_work_size * (double)steps * flops_per_step;
    rc = bench_report(is_gpu ? "gpu" : "opencl-cpu", "fp32", (int)compute_units,
                      elapsed, total_flops, (double)sample);

cleanup:
    if (buffer) {
        clReleaseMemObject(buffer);
    }
    if (kernel) {
        clReleaseKernel(kernel);
    }
    if (program) {
        clReleaseProgram(program);
    }
    if (queue) {
        clReleaseCommandQueue(queue);
    }
    if (context) {
        clReleaseContext(context);
    }
    free(platforms);
    return rc;
}
