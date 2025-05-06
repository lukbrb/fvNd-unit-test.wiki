# Brio-Wu

Avec ce premier problème nous souhaitons tester les solveurs `hlld` et `fivewaves` de `fv2d`, et les comparer aux solveurs hlld et Roe de Athena++. Mis à part les solveurs, nous utiliserons une grille de 512 points et une CFL de 0,4. La reconstruction spatiale utilisée par défaut sera une _PLM_, combinée à un schéma temporel _Runge-Kutta_ d'ordre 2. On note que la divergence de $\vec{B}$ ne pose pas de problème en 1D et ne sera pas étudiée ici.

## Problem Set Up

```python
from datahandler import Fv2dCode, AthenaCode, IniFile
from pathlib import Path
home = Path().home() / "Documents" / "programmes"
```

```python
ini_file = IniFile(home/"fv2d/settings/mhd_sod_x.ini")
ini_file.set_param("mesh", "Nx", 512)
ini_file.set_param("solvers", "CFL", 0.4)
ini_file.set_param("physics", "gamma0", 2.0)

# HLLD solver + RK2
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.write("brio_wu.ini")

# HLLD solver + RK2 without div cleaning
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.write("brio_wu_nodc.ini")

# Five waves solver + RK2 and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.write("brio_wu_5w.ini")

# Five waves solver + Euler time stepping and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.write("brio_wu_5w_euler.ini")

# HLLD solver + Euler time stepping
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.write("brio_wu_euler.ini")
```

```python
# Compile and run the code
fv2d = Fv2dCode(base_path=home/"fv2d")
fv2d.compile()
fv2d.run(inifile="brio_wu.ini")
fv2d.run(inifile="brio_wu_nodc.ini")
fv2d.run(inifile="brio_wu_5w.ini")
fv2d.run(inifile="brio_wu_5w_euler.ini")
fv2d.run(inifile="brio_wu_euler.ini")

```

```python
athena = AthenaCode(home/"athena")
ini_file = IniFile(home/"athena/inputs/mhd/athinput.bw", athena_fmt=True)
ini_file.set_param("mesh", "nx1", 512)
ini_file.set_param("time", "cfl_number", 0.4)
ini_file.set_param("time", "tlim", 0.2)
ini_file.write("athinput.bw")
athena.compile(ini_file)
athena.run(inifile="athinput.bw")
```

## Data Analysis

```python
import numpy as np
import matplotlib.pyplot as plt
from datahandler import AthenaTabular, Fv2DH5
from pathlib import Path
```

```python
athena_data_path = Path("athena_output")
athena_data_file = list(sorted(athena_data_path.glob("*.tab")))[-1]
athena_data = AthenaTabular(athena_data_file)
athena_data.rescale() # by default on this test, the domain on AThena is [-0.5, 0.5] and on fv2d is [0, 1]
```

```python
# hlld + RK2 Data
fv2d_data_path = Path("fv2d_output")
fv2d_data = Fv2DH5(fv2d_data_path/"run_brio_wu.h5", reshape=True)
fv2d_data_5w = Fv2DH5(fv2d_data_path/"run_brio_wu_5w.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_5we = Fv2DH5(fv2d_data_path/"run_brio_wu_5w_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_e = Fv2DH5(fv2d_data_path/"run_brio_wu_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_nodc = Fv2DH5(fv2d_data_path/"run_brio_wu_nodc.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
```

![Brio-Wu density profile at t=0.2](imgs/brio_wu_rho.png)
![Brio and Wu Test pressure profile at t=0.2](imgs/brio_wu_p.png)
![Brio and Wu Test x-velocity profile at t=0.2](imgs/brio_wu_vx.png)
![Brio and Wu Test y-velocity profile at t=0.2](imgs/brio_wu_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu_By.png)

## Error Analysis

```python
plot_error("rho", longname=r"$\rho$", error_type=absolute_error)
plot_error("u", longname=r"$v_x$", error_type=absolute_error)
plot_error("v", longname=r"$v_y$", error_type=absolute_error)
plot_error("p", longname=r"$P$", error_type=absolute_error)
plot_error("By", longname=r"$B_y$", error_type=absolute_error)
```

## Analyse d'erreurs

Ci-dessous nous traçons les erreurs absolues des solveurs fv2d par rapport à la solution de référence donnée par Athena++. Sont également données les normes $L_2$.

![Absolute error on the density profile at t=0.2](imgs/brio_wu_err_rho.png)
![Brio and Wu Test pressure profile at t=0.2](imgs/brio_wu_err_p.png)
![Brio and Wu Test x-velocity profile at t=0.2](imgs/brio_wu_err_vx.png)
![Brio and Wu Test y-velocity profile at t=0.2](imgs/brio_wu_err_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu_err_By.png)

Finalement, nous regardons la convergence de nos solveurs en fonction du nombre de cellules. Sont tracés ici les résultats obtenus pour $\rho$ avec les solveurs **HLLD** et **Cinq Ondes** et, $N_x = (32, 64, 128, 256, 512)$. Nous avons aussi fait varier le schéma temporel.

![Brio and Wu Test Error Convergence](imgs/brio_wu_errconv_rho.png)
