## Brio-Wu II

Avec ce second problème nous continuons de tester les solveurs `hlld` et `fivewaves` de `fv2d`, et de les comparer au solveur `hlld` de Athena++. Mis à part les solveurs, nous utiliserons une grille de 512 points et une CFL de 0,4. La reconstruction spatiale utilisée par défaut sera une _PLM_, combinée à un schéma temporel _Runge-Kutta_ d'ordre 2. On note que la divergence de $\vec{B}$ ne pose pas de problème en 1D et ne sera pas étudiée ici.

Rappel, les états initiaux sont les suivants :

$U_L = (1.000, 0.0, 0.0, 0.0, 1000, 0.0, 1.0 , 0.0)$   et  $U_R = (0.125, 0.0, 0.0, 0.0, 0.100, 0.0, − 1.0, 0.0)$

où l'on écrit les états $U = (\rho, u, v, w, P, B_x, B_y, B_z)$. De plus, on a $t_{end}=0.012$, $L=1.4$ et $\gamma=1.4$

### Problem Set Up


```python
from datahandler import Fv2dCode, AthenaCode, IniFile
from pathlib import Path
home = Path().home() / "Documents"
```


```python
ini_file = IniFile(home/"fv2d/settings/brio_wu2.ini")
ini_file.set_param("mesh", "Nx", 512)
ini_file.set_param("solvers", "CFL", 0.4)
ini_file.set_param("physics", "gamma0", 2.0)

# HLLD solver + RK2
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.write("brio_wu2.ini")

# HLLD solver + RK2 without div cleaning
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.write("brio_wu2_nodc.ini")

# Five waves solver + RK2 and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.write("brio_wu2_5w.ini")

# Five waves solver + Euler time stepping and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.write("brio_wu2_5w_euler.ini")

# HLLD solver + Euler time stepping
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.write("brio_wu2_euler.ini")
```


```python
# Compile and run the code
fv2d = Fv2dCode(base_path=home/"fv2d")
fv2d.compile()
fv2d.run(inifile="brio_wu2.ini")
fv2d.run(inifile="brio_wu2_nodc.ini")
fv2d.run(inifile="brio_wu2_5w.ini")
fv2d.run(inifile="brio_wu2_5w_euler.ini")
fv2d.run(inifile="brio_wu2_euler.ini")
```


```python
athena = AthenaCode(home/"athena")
ini_file = IniFile(home/"athena/inputs/mhd/athinput.bw", athena_fmt=True)
ini_file.set_param("mesh", "nx1", 512)
ini_file.set_param("time", "cfl_number", 0.4)
ini_file.set_param("time", "tlim", 0.012)
ini_file.set_param("mesh", "x1max", 1.4)
ini_file.set_param("mesh", "x1min", 0.0)
ini_file.set_param("problem", "xshock", 0.7) # position de l'interface initiale
ini_file.set_param("problem", "pl", 1000)
ini_file.set_param("problem", "bxl", 0)
ini_file.set_param("problem", "bxr", 0)
ini_file.set_param("job", "problem_id", "Brio-Wu2")
ini_file.write("athinput.bw2")
athena.compile(ini_file)
athena.run(inifile="athinput.bw2")
```

### Data Analysis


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
```


```python
# hlld + RK2 Data
fv2d_data_path = Path("fv2d_output")
fv2d_data = Fv2DH5(fv2d_data_path/"run_brio_wu2.h5", reshape=True)
fv2d_data_5w = Fv2DH5(fv2d_data_path/"run_brio_wu2_5w.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_5we = Fv2DH5(fv2d_data_path/"run_brio_wu2_5w_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_e = Fv2DH5(fv2d_data_path/"run_brio_wu2_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_nodc = Fv2DH5(fv2d_data_path/"run_brio_wu2_nodc.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
```

Nous notons que $v, w, B_x$ et $B_z$ sont nuls sur l'entiereté du domaine

```python
plot_attrs("rho", longname=r"$\rho$")
plot_attrs("u", longname=r"$v_x$")
plot_attrs("By", longname=r"$B_y$")
```

![Brio-Wu density profile at t=0.2](imgs/brio_wu2_rho.png)
![Brio and Wu Test pressure profile at t=0.2](imgs/brio_wu2_p.png)
![Brio and Wu Test x-velocity profile at t=0.2](imgs/brio_wu2_vx.png)
![Brio and Wu Test y-velocity profile at t=0.2](imgs/brio_wu2_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu2_By.png)
    

### Error Analysis

Les valeurs $P$ et $u$ variant sur de grandes échelles, nous adaptons ici le calcul de l'erreur ; pour des valeurs de $P$ et $u$ supérieures à $\epsilon=1$, nous calculons une erreur relative, tandis que pour des valeurs plus petites, nous adoptons une erreur absolue. Le calcul de la norme $L_2$ reste inchangé.

```python
plot_error("rho", longname=r"$\rho$", error_type=absolute_error)
plot_error("u", longname=r"$v_x$", error_type=relative_error, epsilon=1, scale='log')
plot_error("p", longname=r"$P$", error_type=relative_error, epsilon=1, scale='log')
plot_error("By", longname=r"$B_y$", error_type=absolute_error)
```
    
![Absolute error on the density profile at t=0.012](imgs/brio2_wu_err_rho.png)
![Brio and Wu Test pressure profile at t=0.012](imgs/brio_wu2_err_p.png)
![Brio and Wu Test x-velocity profile at t=0.012](imgs/brio_wu2_err_vx.png)
![Brio and Wu Test y-velocity profile at t=0.012](imgs/brio_wu2_err_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu2_err_By.png)

Finalement, nous regardons la convergence de nos solveurs en fonction du nombre de cellules. Sont tracés ici les résultats obtenus pour $\rho$ avec les solveurs **HLLD** et **Cinq Ondes** et, $N_x = (32, 64, 128, 256, 512)$. Nous avons aussi fait varier le schéma temporel.

![Brio and Wu Test Error Convergence](imgs/brio_wu2_errconv_rho.png)
