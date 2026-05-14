/* FastEddy®: SRC/IO/point_probes.c
 * Point-probe time-series extraction module  –  host / C layer.
 *
 * Sampling timing:  The CUDA kernel is called once per sub-timestep
 * inside the NtBatch batch loop (cuda_timeIntDevice.cu) *after* the
 * prognostic fields have been updated.  The rolling GPU buffer is
 * copied to the host and written at the frqOutput output cadence and
 * again at simulation finalization for any partial buffer.
 *
 * Licensed under the Apache License, Version 2.0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <ctype.h>
#include <fempi.h>
#include <parameters.h>
#include <grid.h>
#include <hydro_core.h>
#include <io.h>
#include <point_probes.h>

/*################--- Module variable definitions ---################*/
int   probeSelector   = 0;
int   probeNPoints    = 0;
char *probeInputFile  = NULL;
char *probeVarsStr    = NULL;

int   probeNVars      = 0;
char  probeVarNames[PROBE_MAX_VARS][PROBE_MAX_VARNAME];

float probeReqX[PROBE_MAX_POINTS];
float probeReqY[PROBE_MAX_POINTS];
float probeReqZ[PROBE_MAX_POINTS];
float probeResX[PROBE_MAX_POINTS];
float probeResY[PROBE_MAX_POINTS];
float probeResZ[PROBE_MAX_POINTS];
int   probeGlobalI[PROBE_MAX_POINTS];
int   probeGlobalJ[PROBE_MAX_POINTS];
int   probeGlobalK[PROBE_MAX_POINTS];
int   probeOwnerRank[PROBE_MAX_POINTS];
char  probeIds[PROBE_MAX_POINTS][PROBE_MAX_ID_LEN];

int   probeNLocal     = 0;
int   probeLocalMap[PROBE_MAX_POINTS];
int   probeLocalIJK[PROBE_MAX_POINTS];

int   probeNSamples   = 0;
int   probeSampleCount= 0;
int   probeOutputIndex= 0;
float *probeBuffer_h  = NULL;
int   *probeTimesteps_h = NULL;
float *probeSimtimes_h  = NULL;

/* Internal state */
static FILE *probeCsvFile = NULL;   /* CSV file handle (rank 0 only) */
static int   probeNcid    = -1;    /* NetCDF file id   (rank 0 only) */
static int   probeNcTimeDimId = -1;
static int   probeNcTsVarId   = -1;
static int   probeNcStVarId   = -1;
static int   probeNcVarIds[PROBE_MAX_VARS];
static size_t probeNcTimeIdx  = 0;

/*---------- internal helpers ----------*/

/* Strip leading/trailing whitespace in-place and return pointer */
static char *stripWhitespace(char *s){
    while (*s && isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s) - 1;
    while (end > s && isspace((unsigned char)*end)) { *end = '\0'; end--; }
    return s;
}

/* Parse the comma-separated probeVarsStr into probeVarNames[].
 * Returns the number of variables parsed, or -1 on error.           */
static int parseProbeVars(const char *csv){
    int n = 0;
    char buf[2048];
    strncpy(buf, csv, sizeof(buf)-1);
    buf[sizeof(buf)-1] = '\0';
    char *tok = strtok(buf, ",");
    while (tok && n < PROBE_MAX_VARS) {
        char *s = stripWhitespace(tok);
        if (strlen(s) > 0) {
            strncpy(probeVarNames[n], s, PROBE_MAX_VARNAME-1);
            probeVarNames[n][PROBE_MAX_VARNAME-1] = '\0';
            n++;
        }
        tok = strtok(NULL, ",");
    }
    return n;
}

/* Validate that every requested variable name is known.
 * Returns 0 on success, non-zero on failure.                        */
static int validateProbeVars(void){
    static const char *known[] = {
        "u","v","w","theta","rho","qv","qc","tke", NULL
    };
    for (int v = 0; v < probeNVars; v++) {
        int found = 0;
        for (int k = 0; known[k]; k++) {
            if (strcmp(probeVarNames[v], known[k]) == 0) { found = 1; break; }
        }
        if (!found) {
            printf("ERROR [point_probes]: Unknown probe variable '%s'.\n"
                   "  Supported names: u, v, w, theta, rho, qv, qc, tke\n",
                   probeVarNames[v]);
            fflush(stdout);
            return 1;
        }
        /* Runtime availability check */
        if ((strcmp(probeVarNames[v], "qv") == 0 || strcmp(probeVarNames[v], "qc") == 0)
             && moistureSelector == 0) {
            printf("ERROR [point_probes]: Variable '%s' requested but moistureSelector == 0.\n",
                   probeVarNames[v]);
            fflush(stdout);
            return 1;
        }
        if (strcmp(probeVarNames[v], "qc") == 0 && moistureNvars < 2) {
            printf("ERROR [point_probes]: Variable 'qc' requested but moistureNvars < 2.\n");
            fflush(stdout);
            return 1;
        }
        if (strcmp(probeVarNames[v], "tke") == 0 && TKESelector == 0) {
            printf("ERROR [point_probes]: Variable 'tke' requested but TKESelector == 0.\n");
            fflush(stdout);
            return 1;
        }
    }
    return 0;
}

/* Parse a probe CSV file (probe_id, x, y, z).
 * Returns 0 on success, non-zero on failure.                        */
static int parseProbeFile(const char *path){
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("ERROR [point_probes]: Cannot open probeFile '%s'.\n", path);
        fflush(stdout);
        return 1;
    }
    char line[512];
    int lineNo = 0;
    int p = 0;
    while (fgets(line, sizeof(line), fp)) {
        lineNo++;
        char *s = stripWhitespace(line);
        if (strlen(s) == 0 || s[0] == '#') continue;
        /* Skip header line (may appear after comment lines) */
        if (strstr(s, "probe_id") != NULL) continue;

        char id[PROBE_MAX_ID_LEN];
        float x, y, z;
        int nf = sscanf(s, "%63[^,],%f,%f,%f", id, &x, &y, &z);
        if (nf != 4) {
            printf("ERROR [point_probes]: Malformed line %d in '%s': %s\n", lineNo, path, s);
            fclose(fp);
            return 1;
        }
        if (p >= PROBE_MAX_POINTS) {
            printf("ERROR [point_probes]: Exceeded PROBE_MAX_POINTS (%d).\n", PROBE_MAX_POINTS);
            fclose(fp);
            return 1;
        }
        strncpy(probeIds[p], stripWhitespace(id), PROBE_MAX_ID_LEN-1);
        probeIds[p][PROBE_MAX_ID_LEN-1] = '\0';
        probeReqX[p] = x;
        probeReqY[p] = y;
        probeReqZ[p] = z;
        p++;
    }
    fclose(fp);
    if (probeNPoints > 0 && p != probeNPoints) {
        printf("WARNING [point_probes]: probeNPoints=%d but probeFile has %d entries. Using %d.\n",
               probeNPoints, p, p);
        fflush(stdout);
    }
    probeNPoints = p;
    return 0;
}

/*################--- Module function definitions ---################*/

/*----->>>>> int pointProbesGetParams(); -----------------------------------------------*/
int pointProbesGetParams(){
    int errorCode = 0;

    errorCode = queryIntegerParameter("probeSelector", &probeSelector, 0, 1, PARAM_OPTIONAL);
    if (probeSelector == 0) return 0;

    errorCode = queryIntegerParameter("probeNPoints", &probeNPoints, 0, PROBE_MAX_POINTS, PARAM_OPTIONAL);
    errorCode = queryStringParameter("probeFile", &probeInputFile, PARAM_OPTIONAL);
    errorCode = queryStringParameter("probeVars", &probeVarsStr, PARAM_MANDATORY);

    /* If probeFile is set, coordinates come from the file.
     * Otherwise fall back to numbered inline parameters.                */
    if (probeInputFile == NULL || strlen(probeInputFile) == 0) {
        /* Inline coordinate specification */
        if (probeNPoints <= 0) {
            printf("ERROR [point_probes]: probeSelector=1 but probeNPoints not set and no probeFile.\n");
            fflush(stdout);
            return 1;
        }
        char pname[64];
        for (int p = 0; p < probeNPoints; p++) {
            sprintf(pname, "probeX_%d", p);
            errorCode = queryFloatParameter(pname, &probeReqX[p], -1.0e12f, 1.0e12f, PARAM_MANDATORY);
            sprintf(pname, "probeY_%d", p);
            errorCode = queryFloatParameter(pname, &probeReqY[p], -1.0e12f, 1.0e12f, PARAM_MANDATORY);
            sprintf(pname, "probeZ_%d", p);
            errorCode = queryFloatParameter(pname, &probeReqZ[p], -1.0e12f, 1.0e12f, PARAM_MANDATORY);
            sprintf(probeIds[p], "probe%d", p);
        }
    }

    return errorCode;
}

/*----->>>>> int pointProbesInit(); ----------------------------------------------------*/
int pointProbesInit(){
    int errorCode = 0;

    /* Broadcast scalar parameters to all ranks */
    MPI_Bcast(&probeSelector, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (probeSelector == 0) return 0;

    /* Broadcast probeVarsStr length and string */
    int varsLen = 0;
    if (mpi_rank_world == 0 && probeVarsStr) varsLen = (int)strlen(probeVarsStr) + 1;
    MPI_Bcast(&varsLen, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (mpi_rank_world != 0) {
        probeVarsStr = (char *)malloc(varsLen);
    }
    MPI_Bcast(probeVarsStr, varsLen, MPI_CHAR, 0, MPI_COMM_WORLD);

    /* Parse variable names on all ranks */
    probeNVars = parseProbeVars(probeVarsStr);
    if (probeNVars <= 0) {
        if (mpi_rank_world == 0) {
            printf("ERROR [point_probes]: No valid variables in probeVars.\n");
            fflush(stdout);
        }
        return 1;
    }

    /* Validate variable names */
    if (validateProbeVars() != 0) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- Parse probe coordinates (rank 0), then broadcast ---- */
    if (mpi_rank_world == 0) {
        if (probeInputFile != NULL && strlen(probeInputFile) > 0) {
            if (parseProbeFile(probeInputFile) != 0) {
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        /* If probeIds weren't set from file, generate default ids */
        for (int p = 0; p < probeNPoints; p++) {
            if (strlen(probeIds[p]) == 0) sprintf(probeIds[p], "probe%d", p);
        }
    }
    MPI_Bcast(&probeNPoints, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(probeReqX, PROBE_MAX_POINTS, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(probeReqY, PROBE_MAX_POINTS, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(probeReqZ, PROBE_MAX_POINTS, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(probeIds,  PROBE_MAX_POINTS * PROBE_MAX_ID_LEN, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (probeNPoints <= 0) {
        if (mpi_rank_world == 0) {
            printf("ERROR [point_probes]: probeSelector=1 but no probe points defined.\n");
            fflush(stdout);
        }
        return 1;
    }

    /* ---- Resolve nearest grid cells ---- */
    int fldStride = (Nxp + 2*Nh) * (Nyp + 2*Nh) * (Nzp + 2*Nh);
    probeNLocal = 0;

    for (int p = 0; p < probeNPoints; p++) {
        float minDistLocal = FLT_MAX;
        int bestIJK = -1;
        int bestI = -1, bestJ = -1, bestK = -1;

        /* Search only non-halo cells */
        for (int i = Nh; i < Nxp + Nh; i++) {
            for (int j = Nh; j < Nyp + Nh; j++) {
                for (int k = Nh; k < Nzp + Nh; k++) {
                    int ijk = i*(Nyp + 2*Nh)*(Nzp + 2*Nh) + j*(Nzp + 2*Nh) + k;
                    float dx = xPos[ijk] - probeReqX[p];
                    float dy = yPos[ijk] - probeReqY[p];
                    float dz = zPos[ijk] - probeReqZ[p];
                    float dist = dx*dx + dy*dy + dz*dz;
                    if (dist < minDistLocal) {
                        minDistLocal = dist;
                        bestIJK = ijk;
                        bestI = i;
                        bestJ = j;
                        bestK = k;
                    }
                }
            }
        }

        /* Global MPI reduction for the nearest cell */
        struct { float val; int rank; } localMin, globalMin;
        localMin.val  = minDistLocal;
        localMin.rank = mpi_rank_world;
        MPI_Allreduce(&localMin, &globalMin, 1, MPI_FLOAT_INT, MPI_MINLOC, MPI_COMM_WORLD);

        probeOwnerRank[p] = globalMin.rank;

        if (mpi_rank_world == globalMin.rank) {
            /* Store resolved coordinates and build local ownership list */
            probeResX[p] = xPos[bestIJK];
            probeResY[p] = yPos[bestIJK];
            probeResZ[p] = zPos[bestIJK];
            /* Global index: local-non-halo index + rank offset */
            probeGlobalI[p] = (bestI - Nh) + rankXid * Nxp;
            probeGlobalJ[p] = (bestJ - Nh) + rankYid * Nyp;
            probeGlobalK[p] = (bestK - Nh);
            probeLocalMap[probeNLocal] = p;       /* global probe index */
            probeLocalIJK[probeNLocal] = bestIJK; /* local flattened index */
            probeNLocal++;
        }

        /* Broadcast resolved metadata to rank 0 for output */
        float resBuf[3];
        int   idxBuf[3];
        if (mpi_rank_world == globalMin.rank) {
            resBuf[0] = probeResX[p]; resBuf[1] = probeResY[p]; resBuf[2] = probeResZ[p];
            idxBuf[0] = probeGlobalI[p]; idxBuf[1] = probeGlobalJ[p]; idxBuf[2] = probeGlobalK[p];
        }
        MPI_Bcast(resBuf, 3, MPI_FLOAT, globalMin.rank, MPI_COMM_WORLD);
        MPI_Bcast(idxBuf, 3, MPI_INT,   globalMin.rank, MPI_COMM_WORLD);
        probeResX[p] = resBuf[0]; probeResY[p] = resBuf[1]; probeResZ[p] = resBuf[2];
        probeGlobalI[p] = idxBuf[0]; probeGlobalJ[p] = idxBuf[1]; probeGlobalK[p] = idxBuf[2];

        if (mpi_rank_world == 0) {
            printf("  Probe '%s': target (%.1f, %.1f, %.1f) -> resolved (%.1f, %.1f, %.1f)"
                   " rank %d  global (%d,%d,%d)  dist=%.2f m\n",
                   probeIds[p], probeReqX[p], probeReqY[p], probeReqZ[p],
                   probeResX[p], probeResY[p], probeResZ[p],
                   probeOwnerRank[p],
                   probeGlobalI[p], probeGlobalJ[p], probeGlobalK[p],
                   sqrtf(globalMin.val));
            fflush(stdout);
        }
    }

    /* ---- Allocate host buffers ---- */
    probeNSamples = frqOutput;
    probeSampleCount = 0;
    probeOutputIndex = 0;

    /* Global buffer on all ranks (only rank 0 uses the full set for writing,
     * but owning ranks need space for their local portion)                    */
    probeBuffer_h    = (float *)calloc((size_t)probeNVars * probeNPoints * probeNSamples, sizeof(float));
    probeTimesteps_h = (int   *)calloc(probeNSamples, sizeof(int));
    probeSimtimes_h  = (float *)calloc(probeNSamples, sizeof(float));
    if (!probeBuffer_h || !probeTimesteps_h || !probeSimtimes_h) {
        printf("ERROR [point_probes]: Host buffer allocation failed.\n");
        fflush(stdout);
        return 1;
    }

    /* ---- Open output files (rank 0) ---- */
    if (mpi_rank_world == 0) {
        /* CSV output (all modes) */
        char csvPath[512];
        sprintf(csvPath, "%s/%s.probes.csv", outPath, outFileBase);
        probeCsvFile = fopen(csvPath, "w");
        if (!probeCsvFile) {
            printf("ERROR [point_probes]: Cannot open '%s' for writing.\n", csvPath);
            fflush(stdout);
            return 1;
        }
        /* Write CSV header */
        fprintf(probeCsvFile, "timestep,simtime,probe_id,req_x,req_y,req_z,"
                "res_x,res_y,res_z,owner_rank,global_i,global_j,global_k");
        for (int v = 0; v < probeNVars; v++) {
            fprintf(probeCsvFile, ",%s", probeVarNames[v]);
        }
        fprintf(probeCsvFile, "\n");
        fflush(probeCsvFile);

        /* NetCDF output (ioOutputMode == 0) */
        if (ioOutputMode == 0) {
            char ncPath[512];
            int retval;
            sprintf(ncPath, "%s/%s.probes.nc", outPath, outFileBase);
            if ((retval = nc_create(ncPath, NC_NETCDF4, &probeNcid))) {
                printf("ERROR [point_probes]: nc_create failed: %s\n", nc_strerror(retval));
                fflush(stdout);
                return 1;
            }
            /* Define dimensions */
            int probeDimId, strDimId;
            nc_def_dim(probeNcid, "time",    NC_UNLIMITED,    &probeNcTimeDimId);
            nc_def_dim(probeNcid, "nProbes", probeNPoints,    &probeDimId);
            nc_def_dim(probeNcid, "str_len", PROBE_MAX_ID_LEN,&strDimId);

            /* Coordinate / metadata variables (static along time) */
            int tmpVid;
            int dimProbe1d[] = { probeDimId };
            int dimStr2d[]   = { probeDimId, strDimId };
            nc_def_var(probeNcid, "probe_id",    NC_CHAR,  2, dimStr2d,   &tmpVid);
            nc_def_var(probeNcid, "req_x",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "req_y",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "req_z",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "res_x",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "res_y",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "res_z",       NC_FLOAT, 1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "owner_rank",  NC_INT,   1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "global_i",    NC_INT,   1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "global_j",    NC_INT,   1, dimProbe1d, &tmpVid);
            nc_def_var(probeNcid, "global_k",    NC_INT,   1, dimProbe1d, &tmpVid);

            /* Time-varying variables */
            int dimTime1d[]     = { probeNcTimeDimId };
            int dimTimeProbe2d[]= { probeNcTimeDimId, probeDimId };
            nc_def_var(probeNcid, "timestep", NC_INT,   1, dimTime1d,      &probeNcTsVarId);
            nc_def_var(probeNcid, "simtime",  NC_FLOAT, 1, dimTime1d,      &probeNcStVarId);
            for (int v = 0; v < probeNVars; v++) {
                nc_def_var(probeNcid, probeVarNames[v], NC_FLOAT, 2,
                           dimTimeProbe2d, &probeNcVarIds[v]);
            }
            nc_enddef(probeNcid);

            /* Write static metadata using nc_inq_varid for robustness */
            for (int p = 0; p < probeNPoints; p++) {
                size_t startp[2] = { (size_t)p, 0 };
                size_t countp[2] = { 1, strlen(probeIds[p]) };
                int pidVid;
                nc_inq_varid(probeNcid, "probe_id", &pidVid);
                nc_put_vara_text(probeNcid, pidVid, startp, countp, probeIds[p]);
            }
            { /* Write 1-D probe coordinate and index arrays */
              int vid;
              nc_inq_varid(probeNcid, "req_x",      &vid); nc_put_var_float(probeNcid, vid, probeReqX);
              nc_inq_varid(probeNcid, "req_y",      &vid); nc_put_var_float(probeNcid, vid, probeReqY);
              nc_inq_varid(probeNcid, "req_z",      &vid); nc_put_var_float(probeNcid, vid, probeReqZ);
              nc_inq_varid(probeNcid, "res_x",      &vid); nc_put_var_float(probeNcid, vid, probeResX);
              nc_inq_varid(probeNcid, "res_y",      &vid); nc_put_var_float(probeNcid, vid, probeResY);
              nc_inq_varid(probeNcid, "res_z",      &vid); nc_put_var_float(probeNcid, vid, probeResZ);
              nc_inq_varid(probeNcid, "owner_rank", &vid); nc_put_var_int(probeNcid,   vid, probeOwnerRank);
              nc_inq_varid(probeNcid, "global_i",   &vid); nc_put_var_int(probeNcid,   vid, probeGlobalI);
              nc_inq_varid(probeNcid, "global_j",   &vid); nc_put_var_int(probeNcid,   vid, probeGlobalJ);
              nc_inq_varid(probeNcid, "global_k",   &vid); nc_put_var_int(probeNcid,   vid, probeGlobalK);
            }

            nc_sync(probeNcid);
            probeNcTimeIdx = 0;
        }

        printf("  POINT_PROBES: %d probes, %d variables, sampling every timestep, "
               "dumping every %d timesteps.\n", probeNPoints, probeNVars, frqOutput);
        fflush(stdout);
    }

    if (mpi_rank_world == 0) {
        printComment("POINT_PROBES parameters---");
        printParameter("probeSelector", "Point-probe extraction: 0=off, 1=on");
        printParameter("probeNPoints",  "Number of probe locations");
        printParameter("probeVars",     "Comma-separated list of variables to sample");
    }

    return errorCode;
}

/*----->>>>> int pointProbesDump(int nSamples); ----------------------------------------*/
int pointProbesDump(int nSamples){
    if (probeSelector == 0 || nSamples <= 0) return 0;

    /* 1) Copy rolling buffer from device to host (local probes only) */
    cuda_pointProbesCopyToHost(nSamples);

    /* 2) Each owning rank sends its local probe data to rank 0 */
    /*    Buffer layout on device/local host:
     *      probeBuffer_h[v * probeNLocal * probeNSamples + lp * probeNSamples + s]
     *    We need to repack into the global layout:
     *      globalBuf[v * probeNPoints * nSamples + gp * nSamples + s]               */

    /* Rank 0 allocates a global assembly buffer */
    float *globalBuf = NULL;
    if (mpi_rank_world == 0) {
        globalBuf = (float *)calloc((size_t)probeNVars * probeNPoints * nSamples, sizeof(float));
    }

    /* For each probe, owning rank sends data to rank 0.
     * To keep MPI traffic simple, pack all variables for one probe into one message. */
    float *sendBuf = (float *)malloc((size_t)probeNVars * nSamples * sizeof(float));
    float *recvBuf = NULL;
    if (mpi_rank_world == 0) {
        recvBuf = (float *)malloc((size_t)probeNVars * nSamples * sizeof(float));
    }

    for (int p = 0; p < probeNPoints; p++) {
        int owner = probeOwnerRank[p];

        if (mpi_rank_world == owner) {
            /* Find which local index this probe is */
            int lp = -1;
            for (int l = 0; l < probeNLocal; l++) {
                if (probeLocalMap[l] == p) { lp = l; break; }
            }
            if (lp < 0) {
                printf("ERROR [point_probes]: rank %d owns probe %d but can't find local index.\n",
                       mpi_rank_world, p);
                fflush(stdout);
                continue;
            }
            /* Pack: [var0_s0..var0_sN, var1_s0..var1_sN, ...] */
            for (int v = 0; v < probeNVars; v++) {
                memcpy(&sendBuf[v * nSamples],
                       &probeBuffer_h[v * probeNLocal * probeNSamples + lp * probeNSamples],
                       nSamples * sizeof(float));
            }
        }

        if (owner == 0) {
            /* rank 0 owns this probe – copy directly */
            if (mpi_rank_world == 0) {
                for (int v = 0; v < probeNVars; v++) {
                    memcpy(&globalBuf[v * probeNPoints * nSamples + p * nSamples],
                           &sendBuf[v * nSamples],
                           nSamples * sizeof(float));
                }
            }
        } else {
            if (mpi_rank_world == owner) {
                MPI_Send(sendBuf, probeNVars * nSamples, MPI_FLOAT, 0, 2000 + p, MPI_COMM_WORLD);
            } else if (mpi_rank_world == 0) {
                MPI_Recv(recvBuf, probeNVars * nSamples, MPI_FLOAT, owner, 2000 + p,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                for (int v = 0; v < probeNVars; v++) {
                    memcpy(&globalBuf[v * probeNPoints * nSamples + p * nSamples],
                           &recvBuf[v * nSamples],
                           nSamples * sizeof(float));
                }
            }
        }
    }

    /* 3) Rank 0 writes output */
    if (mpi_rank_world == 0) {
        /* CSV output */
        if (probeCsvFile) {
            for (int s = 0; s < nSamples; s++) {
                for (int p = 0; p < probeNPoints; p++) {
                    fprintf(probeCsvFile, "%d,%.6f,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d",
                            probeTimesteps_h[s], probeSimtimes_h[s],
                            probeIds[p],
                            probeReqX[p], probeReqY[p], probeReqZ[p],
                            probeResX[p], probeResY[p], probeResZ[p],
                            probeOwnerRank[p],
                            probeGlobalI[p], probeGlobalJ[p], probeGlobalK[p]);
                    for (int v = 0; v < probeNVars; v++) {
                        fprintf(probeCsvFile, ",%.8e",
                                globalBuf[v * probeNPoints * nSamples + p * nSamples + s]);
                    }
                    fprintf(probeCsvFile, "\n");
                }
            }
            fflush(probeCsvFile);
        }

        /* NetCDF output (appendable time series) */
        if (probeNcid >= 0) {
            float *ncRow = (float *)malloc(probeNPoints * sizeof(float));
            for (int s = 0; s < nSamples; s++) {
                size_t tIdx = probeNcTimeIdx;
                size_t start1[] = { tIdx };
                size_t count1[] = { 1 };
                nc_put_vara_int(probeNcid,   probeNcTsVarId, start1, count1, &probeTimesteps_h[s]);
                nc_put_vara_float(probeNcid, probeNcStVarId, start1, count1, &probeSimtimes_h[s]);

                size_t start2[] = { tIdx, 0 };
                size_t count2[] = { 1, (size_t)probeNPoints };
                for (int v = 0; v < probeNVars; v++) {
                    /* Gather contiguous row for this timestep from strided layout */
                    for (int pp = 0; pp < probeNPoints; pp++) {
                        ncRow[pp] = globalBuf[v * probeNPoints * nSamples + pp * nSamples + s];
                    }
                    nc_put_vara_float(probeNcid, probeNcVarIds[v], start2, count2, ncRow);
                }
                probeNcTimeIdx++;
            }
            free(ncRow);
            nc_sync(probeNcid);
        }
    }

    free(sendBuf);
    if (recvBuf)   free(recvBuf);
    if (globalBuf) free(globalBuf);

    probeOutputIndex++;
    probeSampleCount = 0;

    return 0;
}

/*----->>>>> int pointProbesCleanup(); -------------------------------------------------*/
int pointProbesCleanup(){
    if (probeSelector == 0) return 0;

    if (mpi_rank_world == 0) {
        if (probeCsvFile) { fclose(probeCsvFile); probeCsvFile = NULL; }
        if (probeNcid >= 0) { nc_close(probeNcid); probeNcid = -1; }
    }
    if (probeBuffer_h)    { free(probeBuffer_h);    probeBuffer_h    = NULL; }
    if (probeTimesteps_h) { free(probeTimesteps_h); probeTimesteps_h = NULL; }
    if (probeSimtimes_h)  { free(probeSimtimes_h);  probeSimtimes_h  = NULL; }

    return 0;
}
