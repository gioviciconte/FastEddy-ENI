/* FastEddy®: SRC/IO/point_probes_cuda.cu
 * Point-probe GPU sampling kernel and device memory management.
 *
 * Sampling is invoked once per sub-timestep inside the NtBatch batch
 * loop in cuda_timeIntDevice.cu, immediately after the prognostic
 * fields have been updated for that timestep.
 *
 * Licensed under the Apache License, Version 2.0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fempi.h>
#include <grid.h>
#include <hydro_core.h>
#include <time_integration.h>
#include <io.h>
#include <fecuda_Device_cu.h>
#include <cuda_gridDevice_cu.h>
#include <cuda_hydroCoreDevice_cu.h>
#include <point_probes.h>

/*################--- Device-side variables ---################*/
static float  *probeBuffer_d     = NULL;  /* [nVars * nLocal * nSamples]        */
static float **probeFieldPtrs_d  = NULL;  /* [nVars] array of field base ptrs   */
static int    *probeLocalIJK_d   = NULL;  /* [nLocal] local cell indices        */

/*################--- CUDA kernel ---################*/
/*  Each thread handles one (variable, localProbe) pair.
 *  Total threads = probeNVars * probeNLocal.                         */
__global__ void probesSampleKernel(float **fieldPtrs,
                                   int   *localIJK,
                                   float *buffer,
                                   int    nVars,
                                   int    nLocal,
                                   int    sampleIdx,
                                   int    maxSamples)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int totalWork = nVars * nLocal;
    if (tid >= totalWork) return;

    int varIdx   = tid / nLocal;
    int probeIdx = tid % nLocal;
    int ijk = localIJK[probeIdx];

    float val = fieldPtrs[varIdx][ijk];
    buffer[varIdx * nLocal * maxSamples + probeIdx * maxSamples + sampleIdx] = val;
}

/*################--- C-linkage functions ---################*/

/*----->>>>> int cuda_pointProbesInit(); -----------------------------------------------*/
extern "C" int cuda_pointProbesInit(void){
    if (probeSelector == 0) return 0;
    if (probeNLocal == 0) return 0; /* this rank owns no probes */

    int errorCode = 0;
    int fldStride = (Nxp + 2*Nh) * (Nyp + 2*Nh) * (Nzp + 2*Nh);

    /* ---- 1) Build the field-pointer array on the host ---- */
    float *h_ptrs[PROBE_MAX_VARS];
    for (int v = 0; v < probeNVars; v++) {
        if      (strcmp(probeVarNames[v], "rho")   == 0) h_ptrs[v] = hydroFlds_d + RHO_INDX   * fldStride;
        else if (strcmp(probeVarNames[v], "u")     == 0) h_ptrs[v] = hydroFlds_d + U_INDX     * fldStride;
        else if (strcmp(probeVarNames[v], "v")     == 0) h_ptrs[v] = hydroFlds_d + V_INDX     * fldStride;
        else if (strcmp(probeVarNames[v], "w")     == 0) h_ptrs[v] = hydroFlds_d + W_INDX     * fldStride;
        else if (strcmp(probeVarNames[v], "theta") == 0) h_ptrs[v] = hydroFlds_d + THETA_INDX * fldStride;
        else if (strcmp(probeVarNames[v], "qv")    == 0) h_ptrs[v] = moistScalars_d;
        else if (strcmp(probeVarNames[v], "qc")    == 0) h_ptrs[v] = moistScalars_d + 1 * fldStride;
        else if (strcmp(probeVarNames[v], "tke")   == 0) h_ptrs[v] = sgstkeScalars_d;
        else {
            printf("ERROR [cuda_pointProbesInit]: Unknown variable '%s'.\n", probeVarNames[v]);
            fflush(stdout);
            return 1;
        }
    }

    /* Copy field-pointer array to device */
    gpuErrchk( cudaMalloc((void**)&probeFieldPtrs_d, probeNVars * sizeof(float*)) );
    gpuErrchk( cudaMemcpy(probeFieldPtrs_d, h_ptrs, probeNVars * sizeof(float*),
                           cudaMemcpyHostToDevice) );

    /* ---- 2) Copy local IJK indices to device ---- */
    gpuErrchk( cudaMalloc((void**)&probeLocalIJK_d, probeNLocal * sizeof(int)) );
    gpuErrchk( cudaMemcpy(probeLocalIJK_d, probeLocalIJK, probeNLocal * sizeof(int),
                           cudaMemcpyHostToDevice) );

    /* ---- 3) Allocate the rolling sample buffer on device ---- */
    size_t bufSize = (size_t)probeNVars * probeNLocal * probeNSamples;
    gpuErrchk( cudaMalloc((void**)&probeBuffer_d, bufSize * sizeof(float)) );
    gpuErrchk( cudaMemset(probeBuffer_d, 0, bufSize * sizeof(float)) );

    gpuErrchk( cudaPeekAtLastError() );

    if (mpi_rank_world == 0) {
        printf("  cuda_pointProbesInit: device buffers allocated (%zu floats per rank).\n", bufSize);
        fflush(stdout);
    }

    return errorCode;
}

/*----->>>>> int cuda_pointProbesSample(int sampleIdx); --------------------------------*/
extern "C" int cuda_pointProbesSample(int sampleIdx){
    if (probeSelector == 0 || probeNLocal == 0) return 0;

    int totalWork = probeNVars * probeNLocal;
    int blockSize = 32;
    int nBlocks   = (totalWork + blockSize - 1) / blockSize;

    probesSampleKernel<<<nBlocks, blockSize>>>(
        probeFieldPtrs_d,
        probeLocalIJK_d,
        probeBuffer_d,
        probeNVars,
        probeNLocal,
        sampleIdx,
        probeNSamples);
    gpuErrchk( cudaPeekAtLastError() );

    return 0;
}

/*----->>>>> int cuda_pointProbesCopyToHost(int nSamples); -----------------------------*/
extern "C" int cuda_pointProbesCopyToHost(int nSamples){
    if (probeSelector == 0 || probeNLocal == 0) return 0;

    gpuErrchk( cudaDeviceSynchronize() );

    /* Copy probe sample buffer (field values only;
     * timestep/simtime arrays are maintained on the host side) */
    size_t totalFloats = (size_t)probeNVars * probeNLocal * probeNSamples;
    gpuErrchk( cudaMemcpy(probeBuffer_h, probeBuffer_d,
                           totalFloats * sizeof(float), cudaMemcpyDeviceToHost) );

    gpuErrchk( cudaPeekAtLastError() );
    return 0;
}

/*----->>>>> int cuda_pointProbesCleanup(); --------------------------------------------*/
extern "C" int cuda_pointProbesCleanup(void){
    if (probeSelector == 0) return 0;

    if (probeBuffer_d)     { cudaFree(probeBuffer_d);     probeBuffer_d     = NULL; }
    if (probeFieldPtrs_d)  { cudaFree(probeFieldPtrs_d);  probeFieldPtrs_d  = NULL; }
    if (probeLocalIJK_d)   { cudaFree(probeLocalIJK_d);   probeLocalIJK_d   = NULL; }

    gpuErrchk( cudaPeekAtLastError() );
    return 0;
}
