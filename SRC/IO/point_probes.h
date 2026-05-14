/* FastEddy®: SRC/IO/point_probes.h
 * Point-probe time-series extraction module.
 *
 * GPU-resident sampling of user-specified variables at given physical
 * coordinates.  Probes are sampled every sub-timestep inside the CUDA
 * batch loop and dumped at the same cadence as the regular model output
 * (frqOutput).
 *
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef _POINT_PROBES_H
#define _POINT_PROBES_H

/*-------------- Compile-time limits ---------------*/
#define PROBE_MAX_POINTS  128   /* max probe locations           */
#define PROBE_MAX_VARS     16   /* max sampled variables         */
#define PROBE_MAX_ID_LEN   64   /* max probe-id string length    */
#define PROBE_MAX_VARNAME  64   /* max variable name length      */

/*################--- POINT_PROBES module variable declarations ---################*/
extern int   probeSelector;                              /* 0=off, 1=on                          */
extern int   probeNPoints;                               /* number of probe locations             */
extern char *probeInputFile;                             /* optional CSV with probe coordinates   */
extern char *probeVarsStr;                               /* comma-separated variable names string */

extern int   probeNVars;                                 /* parsed number of variables            */
extern char  probeVarNames[PROBE_MAX_VARS][PROBE_MAX_VARNAME]; /* parsed variable names          */

extern float probeReqX[PROBE_MAX_POINTS];                /* requested x coordinates               */
extern float probeReqY[PROBE_MAX_POINTS];                /* requested y coordinates               */
extern float probeReqZ[PROBE_MAX_POINTS];                /* requested z coordinates               */
extern float probeResX[PROBE_MAX_POINTS];                /* resolved  x coordinates               */
extern float probeResY[PROBE_MAX_POINTS];                /* resolved  y coordinates               */
extern float probeResZ[PROBE_MAX_POINTS];                /* resolved  z coordinates               */
extern int   probeGlobalI[PROBE_MAX_POINTS];             /* global i index                        */
extern int   probeGlobalJ[PROBE_MAX_POINTS];             /* global j index                        */
extern int   probeGlobalK[PROBE_MAX_POINTS];             /* global k index                        */
extern int   probeOwnerRank[PROBE_MAX_POINTS];           /* MPI rank owning each probe            */
extern char  probeIds[PROBE_MAX_POINTS][PROBE_MAX_ID_LEN]; /* string identifiers                 */

extern int   probeNLocal;                                /* probes owned by this rank             */
extern int   probeLocalMap[PROBE_MAX_POINTS];            /* local-to-global probe mapping         */
extern int   probeLocalIJK[PROBE_MAX_POINTS];            /* flattened local index per local probe */

extern int   probeNSamples;                              /* max samples per output window = frqOutput */
extern int   probeSampleCount;                           /* current sample count in rolling buffer    */
extern int   probeOutputIndex;                           /* output file counter                       */
extern float *probeBuffer_h;                             /* host receive buffer [nVars*nPoints*nSamples] */
extern int   *probeTimesteps_h;                          /* timestep indices    [nSamples]              */
extern float *probeSimtimes_h;                           /* simulation times    [nSamples]              */

/*################--- POINT_PROBES module function declarations ---################*/

/*----->>>>> int pointProbesGetParams(); -----------------------------------------------
 * Read point-probe parameters from the input file hash table.
 */
int pointProbesGetParams();

/*----->>>>> int pointProbesInit(); ----------------------------------------------------
 * Broadcast parameters, parse probe file/inline coords, locate nearest
 * grid cells via MPI reduction, open output files.
 * Must be called after gridInit() + gridSecondaryPreparations().
 */
int pointProbesInit();

/*----->>>>> int pointProbesDump(int nSamples); ----------------------------------------
 * Copy rolling buffer from GPU, gather to rank 0, write output.
 * Called at frqOutput cadence and at finalization.
 */
int pointProbesDump(int nSamples);

/*----->>>>> int pointProbesCleanup(); -------------------------------------------------
 * Close output files and free host resources.
 */
int pointProbesCleanup();

/*--- CUDA-layer functions (extern "C", callable from .c files) ---*/
#ifdef __cplusplus
extern "C" {
#endif

/*----->>>>> int cuda_pointProbesInit(); -----------------------------------------------
 * Allocate device buffers, set up field-pointer array.
 * Must be called after cuda_hydroCoreInit().
 */
int cuda_pointProbesInit(void);

/*----->>>>> int cuda_pointProbesSample(int sampleIdx); --------------------------------
 * Launch the probe sampling kernel for one timestep.
 * sampleIdx is the index within the current output window [0, frqOutput).
 */
int cuda_pointProbesSample(int sampleIdx);

/*----->>>>> int cuda_pointProbesCopyToHost(int nSamples); -----------------------------
 * Copy the rolling buffer from device to host.
 */
int cuda_pointProbesCopyToHost(int nSamples);

/*----->>>>> int cuda_pointProbesCleanup(); --------------------------------------------
 * Free all device memory.
 */
int cuda_pointProbesCleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* _POINT_PROBES_H */
