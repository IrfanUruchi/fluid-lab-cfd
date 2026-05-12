FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    gfortran \
    mpich \
    libmpich-dev \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

RUN gfortran -O3 -ffast-math -funroll-loops \
    solvers/fortran_cpu/fluid_cpu.f90 \
    -o solvers/fortran_cpu/fluid_cpu

RUN mpif90 -O3 -ffast-math -funroll-loops \
    solvers/fortran_mpi/fluid_mpi.f90 \
    -o solvers/fortran_mpi/fluid_mpi

RUN nvcc -O3 -use_fast_math \
    solvers/cuda_gpu/fluid_cuda.cu \
    -o solvers/cuda_gpu/fluid_cuda

CMD ["python3", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
