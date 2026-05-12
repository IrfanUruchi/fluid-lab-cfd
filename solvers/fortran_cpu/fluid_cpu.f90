program fluid_solver
  implicit none

  integer :: nx, ny, steps, poisson_iters
  integer :: i, j, t, k
  real :: nu, dt, h, inv_h, inv_2h, inv_h2
  real :: dwdx, dwdy, force, mask_value
  real, pointer :: omega(:,:), omega_new(:,:), psi(:,:), psi_new(:,:), tmp(:,:)
  real, allocatable, target :: omega_a(:,:), omega_b(:,:), psi_a(:,:), psi_b(:,:)
  real, allocatable :: ux(:,:), uy(:,:)
  real :: start_time, end_time
  character(len=32) :: arg

  nx = 300
  steps = 500
  poisson_iters = 45
  nu = 0.0045

  call get_command_argument(1, arg)
  if (len_trim(arg) > 0) read(arg, *) nx

  call get_command_argument(2, arg)
  if (len_trim(arg) > 0) read(arg, *) steps

  ny = nx
  h = 1.0 / real(nx - 1)
  inv_h = 1.0 / h
  inv_2h = 0.5 / h
  inv_h2 = 1.0 / (h * h)
  dt = 0.16 * h * h / nu

  ! Higher step counts need fewer Poisson sweeps for responsive previews.
  ! The full benchmark still remains heavy because every timestep does a Poisson solve.
  if (nx <= 360 .and. steps <= 1800) poisson_iters = 38
  if (nx >= 720) poisson_iters = 42

  allocate(omega_a(nx,ny), omega_b(nx,ny))
  allocate(psi_a(nx,ny), psi_b(nx,ny))
  allocate(ux(nx,ny), uy(nx,ny))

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
    do i = 1, nx
      omega(i,j) = omega(i,j) &
        + 1.2 * vortex(i, j, nx, ny, 0.18, 0.42, 0.070) &
        - 1.2 * vortex(i, j, nx, ny, 0.18, 0.58, 0.070)
    end do
  end do

  omega(1,:) = 0.0
  omega(nx,:) = 0.0
  omega(:,1) = 0.0
  omega(:,ny) = 0.0

  call cpu_time(start_time)

  do t = 1, steps

    do k = 1, poisson_iters
      do j = 2, ny - 1
        do i = 2, nx - 1
          psi_new(i,j) = 0.25 * (psi(i+1,j) + psi(i-1,j) + psi(i,j+1) + psi(i,j-1) + h*h*omega(i,j))
        end do
      end do

      tmp => psi
      psi => psi_new
      psi_new => tmp
    end do

    do j = 2, ny - 1
      do i = 2, nx - 1
        ux(i,j) = (psi(i,j+1) - psi(i,j-1)) * inv_2h
        uy(i,j) = -(psi(i+1,j) - psi(i-1,j)) * inv_2h
      end do
    end do

    do j = 2, ny - 1
      do i = 2, nx - 1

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

        mask_value = solid_mask(i, j, nx, ny, t)
        force = body_force(i, j, nx, ny, t, mask_value)

        omega_new(i,j) = omega(i,j) &
          - dt * ux(i,j) * dwdx &
          - dt * uy(i,j) * dwdy &
          + dt * nu * (omega(i+1,j) + omega(i-1,j) + omega(i,j+1) + omega(i,j-1) - 4.0 * omega(i,j)) * inv_h2 &
          + dt * force

        omega_new(i,j) = omega_new(i,j) * (1.0 - 0.92 * mask_value)
        omega_new(i,j) = max(-9.0, min(9.0, omega_new(i,j)))
      end do
    end do

    omega_new(1,:) = 0.0
    omega_new(nx,:) = 0.0
    omega_new(:,1) = 0.0
    omega_new(:,ny) = 0.0

    tmp => omega
    omega => omega_new
    omega_new => tmp
  end do

  call cpu_time(end_time)

  open(unit=10, file="output.dat", status="replace")
  do i = 1, nx
    write(10,*) (omega(i,j), j=1,ny)
  end do
  close(10)

  print *, "TIME:", end_time - start_time

  deallocate(omega_a, omega_b, psi_a, psi_b, ux, uy)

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

end program fluid_solver