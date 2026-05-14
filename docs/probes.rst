Point Probes
============

The **point-probe** feature extracts time-series of user-selected variables
at one or more physical coordinates.  Values are sampled on the GPU every
sub-timestep and dumped at the same cadence as regular model output
(``frqOutput``).

Purpose
-------

Point probes provide high-frequency time-series at specific locations
without writing full 3-D fields at every timestep.  Typical uses include
comparison with tower measurements, virtual met-mast output, and
turbulence spectra computation.

Input Parameters
----------------

Add the following block to the FastEddy input file:

.. code-block:: text

   #--POINT_PROBES
   probeSelector = 1
   probeNPoints  = 2
   probeFile     = ./probes/FortCollins_probes.csv
   probeVars     = u,v,w,theta,qv

.. list-table:: Probe parameters
   :header-rows: 1
   :widths: 25 10 65

   * - Parameter
     - Default
     - Description
   * - ``probeSelector``
     - 0
     - Enable (1) or disable (0) probe extraction.
   * - ``probeNPoints``
     - 0
     - Number of probe locations (only needed for inline specification).
   * - ``probeFile``
     - (none)
     - Path to a CSV file listing probe coordinates.
   * - ``probeVars``
     - (required)
     - Comma-separated list of variable names to sample.
   * - ``probeX_N``, ``probeY_N``, ``probeZ_N``
     - —
     - Inline coordinate fallback (``N`` = 0, 1, …).

Coordinate Convention
---------------------

Probe coordinates are specified in model-domain metres and must match the
coordinate system of ``xPos``, ``yPos``, ``zPos``.  For real cases this is
typically the WRF-to-FastEddy interpolation grid with the origin at the
south-west corner and z as metres above sea level.

The module finds the **nearest grid cell** to the requested coordinates using
all three spatial dimensions, accounting for terrain-following coordinate
deformation.  A global MPI reduction ensures that each probe is assigned to
the rank with the globally closest cell.

Probe File Format
-----------------

A simple CSV with one probe per row:

.. code-block:: text

   probe_id,x,y,z
   tower01,3360.0,3375.0,50.0
   tower02,3400.0,3400.0,200.0

Lines beginning with ``#`` are treated as comments.

Supported Variable Names
------------------------

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Name
     - Field
     - Prerequisite
   * - ``u``
     - Zonal velocity
     - always available
   * - ``v``
     - Meridional velocity
     - always available
   * - ``w``
     - Vertical velocity
     - always available
   * - ``theta``
     - Potential temperature
     - always available
   * - ``rho``
     - Air density
     - always available
   * - ``qv``
     - Water-vapor mixing ratio
     - ``moistureSelector > 0``
   * - ``qc``
     - Cloud-water mixing ratio
     - ``moistureSelector > 0``, ``moistureNvars >= 2``
   * - ``tke``
     - Sub-grid TKE
     - ``TKESelector > 0``

Requesting an unsupported or unavailable variable causes a fatal error with
a clear message listing the valid names.

Output Files
------------

Two output files are written to ``outPath``:

1. **CSV** (always): ``<outFileBase>.probes.csv``

   One row per (timestep, probe) pair with columns::

     timestep, simtime, probe_id, req_x, req_y, req_z,
     res_x, res_y, res_z, owner_rank, global_i, global_j, global_k,
     <var1>, <var2>, ...

2. **NetCDF** (when ``ioOutputMode == 0``): ``<outFileBase>.probes.nc``

   Dimensions: ``time`` (unlimited), ``nProbes``, ``str_len``.
   Static metadata variables: ``probe_id``, ``req_x/y/z``, ``res_x/y/z``,
   ``owner_rank``, ``global_i/j/k``.
   Time-varying variables: ``timestep(time)``, ``simtime(time)``,
   and one ``<var>(time, nProbes)`` per requested variable.

Sampling Timing
---------------

Probes are sampled inside the CUDA batch timestep loop
(``cuda_timeIntDeviceCommence``) **after** the prognostic fields have been
updated for each sub-timestep.  This means samples correspond to the
field state at the end of each Runge–Kutta integration step.

The GPU rolling buffer holds ``frqOutput`` samples (one per timestep).
When the regular model output fires (``it % frqOutput == 0``), the buffer
is copied to the host, gathered to rank 0 via MPI, and written to disk.
Any partially filled buffer at simulation end is flushed during
finalization.

MPI Behaviour
-------------

* All ranks parse and broadcast the probe configuration identically.
* Each rank searches its non-halo cells for the nearest grid point to
  each probe, then a global ``MPI_Allreduce(MPI_MINLOC)`` determines the
  owning rank.
* Only the owning rank launches the sampling kernel for its probes.
* At dump time, owning ranks send their local buffers to rank 0 via
  ``MPI_Send`` / ``MPI_Recv``, and rank 0 writes the consolidated output.

Performance
-----------

The sampling kernel is lightweight: one CUDA thread per
(variable × probe) pair, launched from a single block.  No device
synchronisation is required beyond the implicit ordering within the
batch loop.  There are no device-to-host copies during the batch;
the rolling buffer is copied once per output interval.
