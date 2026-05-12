const mode = document.getElementById("mode");

const grid = document.getElementById("grid");
const iterations = document.getElementById("iterations");
const mpi = document.getElementById("mpi");

const gridInput = document.getElementById("gridInput");
const iterationsInput = document.getElementById("iterationsInput");
const mpiInput = document.getElementById("mpiInput");

const result = document.getElementById("result");
const runBtn = document.getElementById("runBtn");
const stopBtn = document.getElementById("stopBtn");
const benchmarkBtn = document.getElementById("benchmarkBtn");
const outputImage = document.getElementById("outputImage");

let shouldStop = false;
let detectedCpuCores = null;

async function loadSystemInfo() {
  try {
    const res = await fetch("/api/system-info");
    const data = await res.json();

    if (data.cpu_cores) {
      detectedCpuCores = Number(data.cpu_cores);

      result.textContent =
        `Detected CPU cores/threads: ${detectedCpuCores}\n` +
        `Recommended MPI processes: ${data.recommended_mpi_processes}\n\n` +
        `Waiting...`;
    }
  } catch (err) {
    detectedCpuCores = null;
    result.textContent = "Waiting...";
  }
}

function bindRangeAndNumber(range, number) {
  range.addEventListener("input", () => {
    number.value = range.value;
  });

  number.addEventListener("input", () => {
    let value = Number(number.value);

    if (Number.isNaN(value)) {
      value = Number(range.value);
    }

    const min = Number(range.min);
    const max = Number(range.max);
    const step = Number(range.step || 1);

    value = Math.max(min, Math.min(max, value));

    if (step > 0) {
      value = Math.round(value / step) * step;
    }

    range.value = value;
    number.value = value;
  });
}

bindRangeAndNumber(grid, gridInput);
bindRangeAndNumber(iterations, iterationsInput);
bindRangeAndNumber(mpi, mpiInput);

function updateMPIVisibility() {
  const showMPI = mode.value === "mpi";

  mpi.style.display = showMPI ? "block" : "none";
  mpiInput.style.display = showMPI ? "block" : "none";

  const label = document.querySelector('label[for="mpi"]');
  if (label) {
    label.style.display = showMPI ? "block" : "none";
  }
}

function getPayload() {
  return {
    mode: mode.value,
    grid_size: Number(gridInput.value),
    iterations: Number(iterationsInput.value),
    mpi_processes: Number(mpiInput.value)
  };
}

function lockButtons(text) {
  runBtn.disabled = true;
  benchmarkBtn.disabled = true;
  stopBtn.disabled = false;
  runBtn.textContent = text;
}

function unlockButtons() {
  runBtn.disabled = false;
  benchmarkBtn.disabled = false;
  stopBtn.disabled = true;
  runBtn.textContent = "Run Simulation Preview";
  benchmarkBtn.textContent = "Run Benchmark";
}

function checkMPISettings(payload, isBenchmark = false) {
  if (payload.mode !== "mpi") {
    return true;
  }

  if (payload.grid_size % payload.mpi_processes !== 0) {
    result.textContent =
      `MPI error: grid size ${payload.grid_size} must be divisible by ${payload.mpi_processes} processes.`;
    return false;
  }

  if (
    detectedCpuCores !== null &&
    payload.mpi_processes > detectedCpuCores
  ) {
    const message = isBenchmark
      ? `Warning: this machine has ${detectedCpuCores} CPU cores/threads, but the benchmark will test up to ${payload.mpi_processes} MPI processes.\n\nThis oversubscribes the CPU and may make high process counts slower.\n\nContinue benchmark anyway?`
      : `Warning: this machine has ${detectedCpuCores} CPU cores/threads, but you selected ${payload.mpi_processes} MPI processes.\n\nThis oversubscribes the CPU and may make the simulation slower or unstable.\n\nContinue anyway?`;

    const ok = confirm(message);

    if (!ok) {
      result.textContent =
        `Cancelled because ${payload.mpi_processes} MPI processes would oversubscribe ${detectedCpuCores} CPU cores.`;
      return false;
    }
  }

  return true;
}

mode.addEventListener("change", updateMPIVisibility);
updateMPIVisibility();

loadSystemInfo();

runBtn.textContent = "Run Simulation Preview";
stopBtn.disabled = true;

stopBtn.addEventListener("click", () => {
  shouldStop = true;
  result.textContent += "\n\nStopping after current frame...";
});

runBtn.addEventListener("click", async () => {
  shouldStop = false;
  lockButtons("Running...");

  outputImage.src = "";
  result.textContent = "Starting simulation preview...";

  const payload = getPayload();

  if (!checkMPISettings(payload, false)) {
    unlockButtons();
    return;
  }

  try {
    await fetch("/api/reset", { method: "POST" });
  } catch (err) {
    result.textContent = "Reset error: " + err.message;
    unlockButtons();
    return;
  }

  async function loop() {
    if (shouldStop) {
      result.textContent += "\nStopped.";
      unlockButtons();
      return;
    }

    try {
      const res = await fetch("/api/run-step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await res.json();

      if (data.status === "error") {
        result.textContent = "Backend error: " + data.message;
        unlockButtons();
        return;
      }

      if (!data.image) {
        result.textContent = "No image returned from backend.";
        unlockButtons();
        return;
      }

      outputImage.src = "data:image/png;base64," + data.image;

      result.textContent =
`Mode: ${data.mode}

Step: ${data.step}
Frame runtime: ${data.runtime_seconds} sec
Grid: ${payload.grid_size} x ${payload.grid_size}`;

      if (payload.mode === "gpu" || payload.mode === "cuda") {
        result.textContent +=
`

CUDA note:
Preview uses CUDA runtime, but image rendering also includes Python, PNG encoding, and browser refresh.
Use benchmark mode for performance comparison.`;
      }

      if (data.step >= payload.iterations) {
        unlockButtons();
        return;
      }

      setTimeout(loop, 40);

    } catch (err) {
      result.textContent = "Frontend error: " + err.message;
      unlockButtons();
    }
  }

  loop();
});

benchmarkBtn.addEventListener("click", async () => {
  benchmarkBtn.textContent = "Running...";
  runBtn.disabled = true;
  benchmarkBtn.disabled = true;
  stopBtn.disabled = true;

  const payload = getPayload();

  if (!checkMPISettings(payload, true)) {
    unlockButtons();
    return;
  }

  result.textContent = "Running benchmark. This may take some time...";

  try {
    const res = await fetch("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();

    if (data.status !== "ok") {
      result.textContent = "Backend error: " + data.message;
      unlockButtons();
      return;
    }

    let output = "";
    output += `CPU baseline: ${data.cpu_baseline} sec\n\n`;

    if (data.cuda_runtime !== undefined) {
      output += `CUDA GPU runtime: ${data.cuda_runtime} sec\n`;
      output += `CUDA speedup: ${data.cuda_speedup}x\n\n`;
    }

    if (data.cuda_note !== undefined) {
      output += `CUDA note: ${data.cuda_note}\n\n`;
    }

    if (data.results) {
      data.results.forEach(r => {
        if (r.note) {
          output +=
`Processes: ${r.processes}
Skipped: ${r.note}

`;
        } else {
          output +=
`Processes: ${r.processes}
Runtime: ${r.runtime} sec
Speedup: ${r.speedup}x
Efficiency: ${(r.efficiency * 100).toFixed(1)}%

`;
        }
      });
    }

    output +=
`Note:
More MPI processes are not always faster because this solver has communication overhead during halo exchange.`;

    result.textContent = output;

  } catch (err) {
    result.textContent = "Frontend error: " + err.message;
  }

  unlockButtons();
});