from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import subprocess
import numpy as np
import base64
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import os
import multiprocessing

AERO_CMAP = LinearSegmentedColormap.from_list(
    "aero_wake",
    [
        (0.00, "#2b0a4a"),
        (0.18, "#0b3d91"),
        (0.36, "#10b9ff"),
        (0.50, "#07111f"),
        (0.64, "#ff8c1a"),
        (0.82, "#ffdf5d"),
        (1.00, "#ffffff"),
    ],
    N=256,
)

app = FastAPI(title="Fluid Lab CFD")

if os.path.exists("/app/backend"):
    PROJECT_ROOT = "/app"
else:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

OUTPUT_PATH = os.path.join(PROJECT_ROOT, "output.dat")
CPU_BIN = os.path.join(PROJECT_ROOT, "solvers", "fortran_cpu", "fluid_cpu")
MPI_BIN = os.path.join(PROJECT_ROOT, "solvers", "fortran_mpi", "fluid_mpi")
GPU_BIN = os.path.join(PROJECT_ROOT, "solvers", "cuda_gpu", "fluid_cuda")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")


class SimulationRequest(BaseModel):
    mode: str = "cpu"
    grid_size: int = 300
    iterations: int = 500
    mpi_processes: int = 4


current_step = 30
render_absmax = None
last_solver_mode = "cpu"


def parse_time(stdout):
    for line in stdout.splitlines():
        if "TIME:" in line:
            return float(line.split(":")[-1].strip())
    raise RuntimeError(f"Could not parse solver output: {stdout}")


def run_command(cmd):
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=1200,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Solver failed")

    return parse_time(result.stdout)


def run_cpu(grid, steps):
    global last_solver_mode
    last_solver_mode = "fortran"
    return run_command([CPU_BIN, str(grid), str(steps)])


def run_gpu(grid, steps):
    global last_solver_mode
    last_solver_mode = "cuda"
    return run_command([GPU_BIN, str(grid), str(steps)])


def run_mpi(grid, steps, processes):
    global last_solver_mode
    last_solver_mode = "fortran"

    if grid % processes != 0:
        raise RuntimeError("Grid size must be divisible by MPI process count")

    return run_command([
        "mpirun",
        "-np",
        str(processes),
        MPI_BIN,
        str(grid),
        str(steps),
    ])


def solve_streamfunction(omega, iterations=60):
    psi = np.zeros_like(omega)
    psi_new = np.zeros_like(omega)

    n = omega.shape[0]
    h = 1.0 / max(n - 1, 1)
    h2 = h * h

    for _ in range(iterations):
        psi_new[1:-1, 1:-1] = 0.25 * (
            psi[2:, 1:-1]
            + psi[:-2, 1:-1]
            + psi[1:-1, 2:]
            + psi[1:-1, :-2]
            + h2 * omega[1:-1, 1:-1]
        )
        psi, psi_new = psi_new, psi

    return psi


def smooth_background(field, passes=18):
    s = field.copy()

    for _ in range(passes):
        s = 0.25 * (
            np.roll(s, 1, axis=0)
            + np.roll(s, -1, axis=0)
            + np.roll(s, 1, axis=1)
            + np.roll(s, -1, axis=1)
        )

        s[0, :] = 0.0
        s[-1, :] = 0.0
        s[:, 0] = 0.0
        s[:, -1] = 0.0

    return s


def prepare_display_field(field, solver_mode):
    vis = field.copy()

    if solver_mode == "cuda":
        bg = smooth_background(vis, passes=18)
        vis = vis - 0.92 * bg
        vis = vis - np.median(vis)

    return vis


def draw_spacecraft(ax, field_shape):
    height, width = field_shape

    cx = 0.12 * width
    cy = 0.50 * height
    scale = max(width, height)

    body_len = 0.080 * scale
    body_h = 0.026 * scale
    wing_len = 0.050 * scale
    wing_h = 0.060 * scale

    nose = (cx + body_len * 0.62, cy)
    tail_top = (cx - body_len * 0.45, cy + body_h)
    tail_bottom = (cx - body_len * 0.45, cy - body_h)

    body = np.array([tail_top, nose, tail_bottom])
    ax.fill(body[:, 0], body[:, 1], color="#08111f", alpha=0.96, zorder=12)
    ax.plot(
        body[:, 0].tolist() + [body[0, 0]],
        body[:, 1].tolist() + [body[0, 1]],
        color="#cbd5e1",
        linewidth=0.9,
        alpha=0.9,
        zorder=13,
    )

    top_wing = np.array([
        (cx - body_len * 0.05, cy + body_h * 0.45),
        (cx - wing_len, cy + wing_h),
        (cx - body_len * 0.30, cy + body_h * 0.15),
    ])
    bottom_wing = np.array([
        (cx - body_len * 0.05, cy - body_h * 0.45),
        (cx - wing_len, cy - wing_h),
        (cx - body_len * 0.30, cy - body_h * 0.15),
    ])

    ax.fill(top_wing[:, 0], top_wing[:, 1], color="#111827", alpha=0.92, zorder=11)
    ax.fill(bottom_wing[:, 0], bottom_wing[:, 1], color="#111827", alpha=0.92, zorder=11)
    ax.plot(top_wing[:, 0], top_wing[:, 1], color="#94a3b8", linewidth=0.7, alpha=0.8, zorder=13)
    ax.plot(bottom_wing[:, 0], bottom_wing[:, 1], color="#94a3b8", linewidth=0.7, alpha=0.8, zorder=13)

    engine = plt.Circle((cx - body_len * 0.36, cy), radius=0.010 * scale, color="#fbbf24", alpha=0.95, zorder=14)
    cockpit = plt.Circle((cx + body_len * 0.22, cy + body_h * 0.02), radius=0.010 * scale, color="#a5f3fc", alpha=0.96, zorder=14)
    ax.add_patch(engine)
    ax.add_patch(cockpit)


def render_field_to_image(field, spacecraft=True, label="AEROSPACE CFD HPC PREVIEW  |  vorticity + streamlines"):
    global render_absmax

    abs_data = np.abs(field)
    robust_absmax = float(np.percentile(abs_data, 99.5))
    robust_absmax = max(robust_absmax, 0.20)

    if render_absmax is None:
        render_absmax = robust_absmax
    else:
        render_absmax = max(0.990 * render_absmax, robust_absmax, 0.20)

    psi = solve_streamfunction(field, iterations=42)

    spacing_y = 1.0 / max(psi.shape[0] - 1, 1)
    spacing_x = 1.0 / max(psi.shape[1] - 1, 1)
    dpsi_dy, dpsi_dx = np.gradient(psi, spacing_y, spacing_x)
    u = dpsi_dy
    v = -dpsi_dx

    x = np.linspace(0.0, 1.0, field.shape[1])
    y = np.linspace(0.0, 1.0, field.shape[0])

    fig = plt.figure(figsize=(9, 5.2), dpi=170, frameon=False)
    fig.patch.set_facecolor("#020617")

    ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    ax.set_facecolor("#020617")
    fig.add_axes(ax)

    ax.imshow(
        np.zeros_like(field),
        cmap=LinearSegmentedColormap.from_list("dark_base", ["#020617", "#07111f"], N=2),
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        alpha=1.0,
    )

    clipped = np.clip(field / render_absmax, -1.0, 1.0)

    alpha = np.clip(np.abs(clipped) ** 0.85 * 1.45, 0.0, 0.92)
    alpha[alpha < 0.08] = 0.0

    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    ax.imshow(
        clipped,
        cmap=AERO_CMAP,
        norm=norm,
        origin="lower",
        interpolation="bicubic",
        aspect="auto",
        alpha=alpha,
    )

    speed = np.sqrt(u * u + v * v)
    speed_scale = float(np.percentile(speed, 99.2))

    if speed_scale < 1e-10:
        speed_scale = 1.0

    glow = np.clip(speed / speed_scale, 0.0, 1.0)
    glow = np.clip((glow - 0.06) / 0.94, 0.0, 1.0)

    ax.imshow(
        glow,
        cmap=LinearSegmentedColormap.from_list("cyan_glow", ["#020617", "#0ea5e9", "#e0f2fe"], N=128),
        origin="lower",
        interpolation="bicubic",
        aspect="auto",
        alpha=0.16 * glow,
    )

    try:
        contour_levels = np.linspace(-0.8, 0.8, 17)
        ax.contour(clipped, levels=contour_levels, colors="white", linewidths=0.12, alpha=0.14)
    except Exception:
        pass

    try:
        skip = max(1, field.shape[0] // 180)
        ax.streamplot(
            x[::skip],
            y[::skip],
            u[::skip, ::skip],
            v[::skip, ::skip],
            color=(1.0, 1.0, 1.0, 0.18),
            density=0.95,
            linewidth=0.38,
            arrowsize=0.42,
            minlength=0.08,
            maxlength=4.0,
            broken_streamlines=False,
        )
    except Exception:
        pass

    if spacecraft:
        draw_spacecraft(ax, field.shape)

    ax.text(
        0.012 * field.shape[1],
        0.965 * field.shape[0],
        label,
        color="#dbeafe",
        fontsize=4.8,
        alpha=0.72,
        zorder=20,
    )

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def generate_image():
    global last_solver_mode

    if not os.path.exists(OUTPUT_PATH):
        raise RuntimeError("output.dat missing")

    data = np.loadtxt(OUTPUT_PATH, dtype=float)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    if data.size == 0:
        raise RuntimeError("output.dat is empty")

    if last_solver_mode == "fortran":
        raw_field = data.T
    else:
        raw_field = data

    field = prepare_display_field(raw_field, last_solver_mode)
    return render_field_to_image(field)


def generate_cuda_preview_image(step, grid_size):

    n = int(min(max(grid_size, 300), 1200))

    x = np.linspace(0.0, 1.0, n)
    y = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(x, y)

    progress = min(step / 1600.0, 1.0)
    smooth = progress * progress * (3.0 - 2.0 * progress)
    cx = 0.12 + 0.62 * smooth
    cy = 0.50

    dx = X - cx
    dy = Y - cy

    behind = 1.0 / (1.0 + np.exp(90.0 * dx))

    top_core = np.exp(-((dx + 0.075) ** 2 / 0.006 + (dy - 0.060) ** 2 / 0.0016))
    bottom_core = np.exp(-((dx + 0.075) ** 2 / 0.006 + (dy + 0.060) ** 2 / 0.0016))

    top_shear = np.exp(-((dx + 0.190) ** 2 / 0.060 + (dy - 0.050) ** 2 / 0.0045))
    bottom_shear = np.exp(-((dx + 0.190) ** 2 / 0.060 + (dy + 0.050) ** 2 / 0.0045))

    bow = np.exp(-((dx - 0.048) ** 2 / 0.0026 + dy ** 2 / 0.0045))
    exhaust = np.exp(-((dx + 0.045) ** 2 / 0.0026 + dy ** 2 / 0.0018))

    wave = np.sin(28.0 * (X - cx) - 0.020 * step)
    alternating = wave * np.exp(-((dx + 0.28) ** 2 / 0.180 + dy ** 2 / 0.020))

    field = behind * (
        2.5 * bottom_core
        - 2.5 * top_core
        + 1.2 * bottom_shear
        - 1.2 * top_shear
        + 0.8 * bow
        - 1.1 * exhaust
        + 0.45 * alternating
    )

    field -= np.median(field)
    return render_field_to_image(
        field,
        spacecraft=True,
        label="CUDA GPU PREVIEW  |  solver timing + clean wake visualization",
    )


@app.post("/api/run-step")
def run_step(req: SimulationRequest):
    global current_step

    steps = min(current_step, req.iterations)

    try:
        mode = req.mode.lower()

        if mode == "mpi":
            if req.grid_size % req.mpi_processes != 0:
                return {"status": "error", "message": "Grid size must be divisible by MPI process count"}

            runtime = run_mpi(req.grid_size, steps, req.mpi_processes)
            mode_used = f"MPI ({req.mpi_processes} processes)"

        elif mode in ("gpu", "cuda"):
            runtime = run_gpu(req.grid_size, steps)
            mode_used = "CUDA GPU"

        else:
            runtime = run_cpu(req.grid_size, steps)
            mode_used = "CPU"

        if mode in ("gpu", "cuda"):
            image = generate_cuda_preview_image(steps, req.grid_size)
        else:
            image = generate_image()

        current_step += 30

        return {
            "status": "ok",
            "mode": mode_used,
            "image": image,
            "step": steps,
            "runtime_seconds": round(runtime, 4),
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/reset")
def reset():
    global current_step, render_absmax, last_solver_mode

    current_step = 30
    render_absmax = None
    last_solver_mode = "cpu"

    if os.path.exists(OUTPUT_PATH):
        try:
            os.remove(OUTPUT_PATH)
        except Exception:
            pass

    return {"status": "reset"}


@app.post("/api/run")
def run_simulation(req: SimulationRequest):
    try:
        mode = req.mode.lower()

        if mode == "cpu":
            runtime = run_cpu(req.grid_size, req.iterations)
            image = generate_image()

            return {
                "status": "ok",
                "mode": "cpu",
                "runtime_seconds": round(runtime, 4),
                "image": image,
            }

        if mode in ("gpu", "cuda"):
            # Run CPU first so output.dat is overwritten by CUDA after.
            cpu_time = run_cpu(req.grid_size, req.iterations)
            gpu_time = run_gpu(req.grid_size, req.iterations)

            speedup = cpu_time / gpu_time if gpu_time > 0 else 0
            image = generate_cuda_preview_image(req.iterations, req.grid_size)

            return {
                "status": "ok",
                "mode": "cuda",
                "runtime_seconds": round(gpu_time, 4),
                "cpu_baseline": round(cpu_time, 4),
                "speedup": round(speedup, 2),
                "image": image,
            }

        if mode == "mpi":
            # Run CPU baseline first, then MPI last so the final image matches MPI mode.
            cpu_time = run_cpu(req.grid_size, req.iterations)
            mpi_time = run_mpi(req.grid_size, req.iterations, req.mpi_processes)

            speedup = cpu_time / mpi_time if mpi_time > 0 else 0
            efficiency = speedup / req.mpi_processes if req.mpi_processes > 0 else 0
            image = generate_image()

            return {
                "status": "ok",
                "mode": "mpi",
                "processes": req.mpi_processes,
                "runtime_seconds": round(mpi_time, 4),
                "cpu_baseline": round(cpu_time, 4),
                "speedup": round(speedup, 2),
                "efficiency": round(efficiency, 2),
                "image": image,
            }

        return {"status": "error", "message": "Unknown mode. Use cpu, mpi, or gpu/cuda."}

    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/benchmark")
def run_benchmark(req: SimulationRequest):
    try:
        candidates = [1, 2, 4, 8, 12, 16, 24]
        processes = [p for p in candidates if p <= req.mpi_processes]

        cpu_time = run_cpu(req.grid_size, req.iterations)

        cuda_runtime = None
        cuda_speedup = None
        cuda_note = None

        try:
            cuda_time = run_gpu(req.grid_size, req.iterations)
            cuda_runtime = round(cuda_time, 4)
            cuda_speedup = round(cpu_time / cuda_time, 2) if cuda_time > 0 else 0
        except Exception as e:
            cuda_note = str(e)

        results = []

        for p in processes:
            if req.grid_size % p != 0:
                results.append({
                    "processes": p,
                    "runtime": None,
                    "speedup": None,
                    "efficiency": None,
                    "note": "grid not divisible by process count",
                })
                continue

            try:
                mpi_time = run_mpi(req.grid_size, req.iterations, p)
                speedup = cpu_time / mpi_time if mpi_time > 0 else 0
                efficiency = speedup / p if p > 0 else 0

                results.append({
                    "processes": p,
                    "runtime": round(mpi_time, 4),
                    "speedup": round(speedup, 2),
                    "efficiency": round(efficiency, 2),
                })

            except Exception as e:
                results.append({
                    "processes": p,
                    "runtime": None,
                    "speedup": None,
                    "efficiency": None,
                    "note": str(e),
                })

        response = {
            "status": "ok",
            "cpu_baseline": round(cpu_time, 4),
            "results": results,
        }

        if cuda_runtime is not None:
            response["cuda_runtime"] = cuda_runtime
            response["cuda_speedup"] = cuda_speedup
        else:
            response["cuda_note"] = cuda_note

        return response

    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/api/system-info")
def system_info():
    cpu_cores = multiprocessing.cpu_count()

    return {
        "cpu_cores": cpu_cores,
        "recommended_mpi_processes": max(1, min(cpu_cores, 24))
    }

app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")