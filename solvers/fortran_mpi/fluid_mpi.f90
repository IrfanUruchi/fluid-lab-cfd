program fluid_mpi
  use mpi
  implicit none

  integer :: ierr, rank, size, left, right
  integer :: nx, ny, steps, local_nx, poisson_iters
  integer :: i, j, t, k, global_i, idx, r, istart, iend
  real :: nu, dt, h, inv_h, inv_2h, inv_h2
  real :: dwdx, dwdy, force, mask_value
  real, pointer :: omega(:,:), omega_new(:,:), psi(:,:), psi_new(:,:), tmp(:,:)
  real, allocatable, target :: omega_a(:,:), omega_b(:,:), psi_a(:,:), psi_b(:,:)
  real, allocatable :: ux(:,:), uy(:,:)
  real, allocatable :: local_buf(:), recv_buf(:), gathered(:,:)
  real, allocatable :: send_left(:), send_right(:), recv_left(:), recv_right(:)
  real :: start_time, end_time
  character(len=32) :: arg

  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, size, ierr)

  left = rank - 1
  right = rank + 1
  if (rank == 0) left = MPI_PROC_NULL
  if (rank == size - 1) right = MPI_PROC_NULL

  nx = 300
  steps = 500
  poisson_iters = 45
  nu = 0.0045

  if (rank == 0) then
    call get_command_argument(1, arg)
    if (len_trim(arg) > 0) read(arg, *) nx

    call get_command_argument(2, arg)
    if (len_trim(arg) > 0) read(arg, *) steps
  end if

  call MPI_Bcast(nx, 1, MPI_INTEGER, 0, MPI_COMM_WORLD, ierr)
  call MPI_Bcast(steps, 1, MPI_INTEGER, 0, MPI_COMM_WORLD, ierr)

  ny = nx

  if (mod(nx, size) /= 0) then
    if (rank == 0) print *, "ERROR: grid size must be divisible by MPI process count"
    call MPI_Finalize(ierr)
    stop
  end if

  h = 1.0 / real(nx - 1)
  inv_h = 1.0 / h
  inv_2h = 0.5 / h
  inv_h2 = 1.0 / (h * h)
  dt = 0.16 * h * h / nu

  if (nx <= 360 .and. steps <= 1800) poisson_iters = 38
  if (nx >= 720) poisson_iters = 42

  local_nx = nx / size

  istart = 2
  iend = local_nx + 1
  if (rank == 0) istart = 3
  if (rank == size - 1) iend = local_nx

  allocate(omega_a(local_nx+2, ny), omega_b(local_nx+2, ny))
  allocate(psi_a(local_nx+2, ny), psi_b(local_nx+2, ny))
  allocate(ux(local_nx+2, ny), uy(local_nx+2, ny))
  allocate(local_buf(local_nx * ny))
  allocate(send_left(ny), send_right(ny), recv_left(ny), recv_right(ny))

  omega => omega_a
  omega_new => omega_b
  psi => psi_a
  psi_new => psi_b

  omega = 0.0
  omega_new = 0.0
  psi = 0.0
  psi_new = 0.0
  ux = 0.0
  uy = 0.0

  do j = 1, ny
    do i = 2, local_nx + 1
      global_i = rank * local_nx + (i - 1)
      omega(i,j) = omega(i,j) &
        + 1.2 * vortex(global_i, j, nx, ny, 0.18, 0.42, 0.070) &
        - 1.2 * vortex(global_i, j, nx, ny, 0.18, 0.58, 0.070)
    end do
  end do

  omega(:,1) = 0.0
  omega(:,ny) = 0.0
  if (rank == 0) omega(2,:) = 0.0
  if (rank == size - 1) omega(local_nx+1,:) = 0.0

  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  start_time = MPI_Wtime()

  do t = 1, steps

    do k = 1, poisson_iters
      call exchange_field(psi, local_nx, ny, left, right, send_left, send_right, recv_left, recv_right, ierr)

      do j = 2, ny - 1
        do i = istart, iend
          psi_new(i,j) = 0.25 * (psi(i+1,j) + psi(i-1,j) + psi(i,j+1) + psi(i,j-1) + h*h*omega(i,j))
        end do
      end do

      tmp => psi
      psi => psi_new
      psi_new => tmp
    end do

    call exchange_field(psi, local_nx, ny, left, right, send_left, send_right, recv_left, recv_right, ierr)

    do j = 2, ny - 1
      do i = istart, iend
        ux(i,j) = (psi(i,j+1) - psi(i,j-1)) * inv_2h
        uy(i,j) = -(psi(i+1,j) - psi(i-1,j)) * inv_2h
      end do
    end do

    call exchange_field(omega, local_nx, ny, left, right, send_left, send_right, recv_left, recv_right, ierr)

    do j = 2, ny - 1
      do i = istart, iend

        if (ux(i,j) >= 0.0) then
          dwdx = (omega(i,j) - omega(i-1,j)) * inv_h
        else
          dwdx = (omega(i+1,j) - omega(i,j)) * inv_h
        end if

        if (uy(i,j) >= 0.0) then
          dwdy = (omega(i,j) - omega(i,j-1)) * inv_h
        else
          dwdy = (omega(i,j+1) - omega(i,j)) * inv_h
        end if

        global_i = rank * local_nx + (i - 1)
        mask_value = solid_mask(global_i, j, nx, ny, t)
        force = body_force(global_i, j, nx, ny, t, mask_value)

        omega_new(i,j) = omega(i,j) &
          - dt * ux(i,j) * dwdx &
          - dt * uy(i,j) * dwdy &
          + dt * nu * (omega(i+1,j) + omega(i-1,j) + omega(i,j+1) + omega(i,j-1) - 4.0 * omega(i,j)) * inv_h2 &
          + dt * force

        omega_new(i,j) = omega_new(i,j) * (1.0 - 0.92 * mask_value)
        omega_new(i,j) = max(-9.0, min(9.0, omega_new(i,j)))
      end do
    end do

    omega_new(:,1) = 0.0
    omega_new(:,ny) = 0.0
    if (rank == 0) omega_new(2,:) = 0.0
    if (rank == size - 1) omega_new(local_nx+1,:) = 0.0

    tmp => omega
    omega => omega_new
    omega_new => tmp
  end do

  call MPI_Barrier(MPI_COMM_WORLD, ierr)
  end_time = MPI_Wtime()

  idx = 0
  do i = 2, local_nx + 1
    do j = 1, ny
      idx = idx + 1
      local_buf(idx) = omega(i,j)
    end do
  end do

  if (rank == 0) then
    allocate(recv_buf(nx * ny))
    allocate(gathered(nx, ny))
  end if

  call MPI_Gather(local_buf, local_nx * ny, MPI_REAL, &
                  recv_buf, local_nx * ny, MPI_REAL, &
                  0, MPI_COMM_WORLD, ierr)

  if (rank == 0) then
    do r = 0, size - 1
      do i = 1, local_nx
        do j = 1, ny
          idx = r * local_nx * ny + (i - 1) * ny + j
          gathered(r * local_nx + i, j) = recv_buf(idx)
        end do
      end do
    end do

    open(unit=10, file="output.dat", status="replace")
    do i = 1, nx
      write(10,*) (gathered(i,j), j=1,ny)
    end do
    close(10)

    print *, "TIME:", end_time - start_time
    deallocate(recv_buf, gathered)
  end if

  deallocate(omega_a, omega_b, psi_a, psi_b, ux, uy)
  deallocate(local_buf, send_left, send_right, recv_left, recv_right)

  call MPI_Finalize(ierr)

contains

  real function vortex(i, j, nx, ny, cx, cy, sigma)
    implicit none
    integer, intent(in) :: i, j, nx, ny
    real, intent(in) :: cx, cy, sigma
    real :: x, y, sx

    x = real(i) - cx * real(nx)
    y = real(j) - cy * real(ny)
    sx = sigma * real(nx)

    vortex = exp(-(x*x + y*y) / (2.0 * sx * sx))
  end function vortex

  real function body_x(t)
    implicit none
    integer, intent(in) :: t
    real :: p, s

    p = min(real(t) / 1850.0, 1.0)
    s = p*p*(3.0 - 2.0*p)
    body_x = 0.11 + 0.74 * s
  end function body_x

  real function solid_mask(i, j, nx, ny, t)
    implicit none
    integer, intent(in) :: i, j, nx, ny, t
    real :: x, y, cx, cy, dx, dy, fuselage, wing1, wing2

    x = real(i - 1) / real(nx - 1)
    y = real(j - 1) / real(ny - 1)
    cx = body_x(t)
    cy = 0.50

    dx = (x - cx) / 0.058
    dy = (y - cy) / 0.026
    fuselage = exp(-(dx*dx + dy*dy))

    wing1 = exp(-(((x - (cx - 0.018)) / 0.040)**2 + ((y - (cy + 0.040)) / 0.014)**2))
    wing2 = exp(-(((x - (cx - 0.018)) / 0.040)**2 + ((y - (cy - 0.040)) / 0.014)**2))

    solid_mask = min(1.0, fuselage + 0.65 * wing1 + 0.65 * wing2)
  end function solid_mask

  real function body_force(i, j, nx, ny, t, core)
    implicit none
    integer, intent(in) :: i, j, nx, ny, t
    real, intent(in) :: core
    real :: x, y, cx, cy, alt, ramp
    real :: top_vortex, bottom_vortex, nose, bow
    real :: wake_top, wake_bottom, wake_center, shear_top, shear_bottom, exhaust

    x = real(i - 1) / real(nx - 1)
    y = real(j - 1) / real(ny - 1)

    cx = body_x(t)
    cy = 0.50
    alt = sin(0.050 * real(t))
    ramp = min(real(t) / 180.0, 1.0)

    nose = exp(-(((x - (cx + 0.050))**2) + ((y - cy)**2)) / (2.0 * 0.018**2))
    bow = exp(-(((x - (cx + 0.075))**2) + ((y - cy)**2)) / (2.0 * 0.040**2))
    top_vortex = exp(-(((x - (cx - 0.040))**2) + ((y - (cy + 0.057))**2)) / (2.0 * 0.020**2))
    bottom_vortex = exp(-(((x - (cx - 0.040))**2) + ((y - (cy - 0.057))**2)) / (2.0 * 0.020**2))

    wake_top = exp(-(((x - (cx - 0.145))**2) + ((y - (cy + 0.047 + 0.012*alt))**2)) / (2.0 * 0.040**2))
    wake_bottom = exp(-(((x - (cx - 0.145))**2) + ((y - (cy - 0.047 + 0.012*alt))**2)) / (2.0 * 0.040**2))
    wake_center = exp(-(((x - (cx - 0.240))**2) + ((y - cy)**2)) / (2.0 * 0.080**2))

    shear_top = exp(-(((x - (cx - 0.210)) / 0.180)**2 + ((y - (cy + 0.060)) / 0.026)**2))
    shear_bottom = exp(-(((x - (cx - 0.210)) / 0.180)**2 + ((y - (cy - 0.060)) / 0.026)**2))
    exhaust = exp(-(((x - (cx - 0.075)) / 0.030)**2 + ((y - cy) / 0.018)**2))

    body_force = ramp * ( &
        780.0 * (bottom_vortex - top_vortex) &
      + 420.0 * alt * (wake_bottom - wake_top) &
      + 130.0 * (shear_bottom - shear_top) &
      - 210.0 * wake_center &
      + 260.0 * nose - 140.0 * bow &
      - 190.0 * exhaust &
      - 130.0 * core )
  end function body_force

  subroutine exchange_field(field, local_nx, ny, left, right, send_left, send_right, recv_left, recv_right, ierr)
    use mpi
    implicit none

    integer, intent(in) :: local_nx, ny, left, right
    integer, intent(out) :: ierr
    real, intent(inout) :: field(local_nx+2, ny)
    real, intent(inout) :: send_left(ny), send_right(ny), recv_left(ny), recv_right(ny)
    integer :: j

    recv_left = 0.0
    recv_right = 0.0

    do j = 1, ny
      send_left(j) = field(2,j)
      send_right(j) = field(local_nx+1,j)
    end do

    call MPI_Sendrecv(send_right, ny, MPI_REAL, right, 0, &
                      recv_left, ny, MPI_REAL, left, 0, &
                      MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)

    call MPI_Sendrecv(send_left, ny, MPI_REAL, left, 1, &
                      recv_right, ny, MPI_REAL, right, 1, &
                      MPI_COMM_WORLD, MPI_STATUS_IGNORE, ierr)

    do j = 1, ny
      field(1,j) = recv_left(j)
      field(local_nx+2,j) = recv_right(j)
    end do
  end subroutine exchange_field

end program fluid_mpi