"""CPU budget for the autonomous entrypoints, applied before library imports."""
import os

# Workstation budget shared by affinity and Kit's worker pools. Lower it for an
# interactive session; raise it to use the machine. Two concurrent GPU runs each
# take this many CPUs, so keep the total below the machine's core count.
CPU_BUDGET = max(1, int(os.environ.get("EXTDEX_CPU_BUDGET", "20")))
# Numerical libraries stay single-threaded by default: the planner's heavy work
# runs on CUDA, and SLSQP over 14-20 parameters loses more to thread start-up
# than it gains. Raise it only if a CPU-side profile shows BLAS is the cost.
THREAD_BUDGET = max(1, int(os.environ.get("EXTDEX_THREAD_BUDGET", "1")))

KIT_CPU_ARGS = (f"--/plugins/carb.tasking.plugin/threadCount={CPU_BUDGET}"
                f" --/plugins/omni.tbb.globalcontrol/maxThreadCount={CPU_BUDGET}")


def limit_cpu_usage():
    """Use at most CPU_BUDGET available Linux CPUs and THREAD_BUDGET library threads.

    Affinity also bounds native simulator workers that ignore thread variables.
    New workers inherit it; existing threads are constrained when called again.
    """
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(THREAD_BUDGET)
    if hasattr(os, "sched_getaffinity"):
        cpus = set(sorted(os.sched_getaffinity(0))[:CPU_BUDGET])
        for thread in os.listdir("/proc/self/task"):
            try:
                os.sched_setaffinity(int(thread), cpus)
            except ProcessLookupError:
                pass  # A native worker exited while enumerating threads.
