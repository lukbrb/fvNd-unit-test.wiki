## Shu-Osher

Avec ce problème nous étudions les solveurs `hlld` et `fivewaves` de `fv2d`, et les comparons au solveur `hlld` de Athena++, combiné à un intégrateur Van Leer de second ordre. Mis à part les solveurs, nous utiliserons une grille de 512 points et une CFL de 0,4. La reconstruction spatiale utilisée par défaut sera une _PLM_, combinée à un schéma temporel _Runge-Kutta_ d'ordre 2. On note que la divergence de $\vec{B}$ ne pose pas de problème en 1D et ne sera pas étudiée ici.

Ce test suit l'intéraction d'une onde de choc supersonique avec des pertubations de densité continues. Ce test permet de vérifier la capacité du du schéma à résoudre des caractéristiques de petites échelles en présence de chocs puissants. Une version MHD a été proposée par Susanto (2014). 

Les paramètres du problèmes sont les suivants :

Le domaine de calcul est $[-5, 5]$ avec des conditions au bord reflectives. A $t=0$, l'interface de choc se situe en $x_0=-4$. Dans la région $x \leq x_0$, un flot supersonique est initialsé avec $(\rho, u, v, w, p, B_x, B_y, B_z) = (3.5, 5.8846, 1.1198, 0, 42.0267, 1, 3.6359, 0)$
Dans le reste du domaine, $x > x_0$, des perturbations stationnaires sont créées avec l'état pimitf suivant $(\rho, u, v, w, p, B_x, B_y, B_z) = (1 + 0.2\sin 5x, 0, 0, 0, 1, 1, 1, 0)$. Le système est évolué jusq'au temps final $t_{end}=0.7$

### Problem Set Up


```python
from datahandler import Fv2dCode, AthenaCode, IniFile
from pathlib import Path
home = Path().home() / "Documents"
```


```python
problem_name = "shu_osher"
problem_title = problem_name.replace('_', ' ').title()
```


```python
ini_file = IniFile(home/f"fv2d/settings/{problem_name}.ini")
ini_file.set_param("mesh", "Nx", 1024)
#ini_file.set_param("mesh", "Ny", 10)
#ni_file.set_param("solvers", "CFL", 0.4)
ini_file.set_param("physics", "gamma0", 5/3)

# HLLD solver + RK2
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.write(f"{problem_name}_dc.ini")

# HLLD solver + RK2 without div cleaning
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.write(f"{problem_name}_nodc.ini")

# Five waves solver + RK2 and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.write(f"{problem_name}_5w.ini")

# Five waves solver + Euler time stepping and div cleaning
ini_file.set_param("solvers", "riemann_solver", "fivewaves")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.set_param("solvers", "reconstruction", "pcm")
ini_file.write(f"{problem_name}_5w_euler.ini")

# HLLD solver + Euler time stepping
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.set_param("solvers", "div_cleaning", "none")
ini_file.set_param("solvers", "reconstruction", "pcm")
ini_file.write(f"{problem_name}_euler.ini")
```


```python
# Compile and run the code
fv2d = Fv2dCode(base_path=home/"fv2d")
#fv2d.compile()
fv2d.run(inifile=f"{problem_name}_dc.ini")
fv2d.run(inifile=f"{problem_name}_nodc.ini")
fv2d.run(inifile=f"{problem_name}_5w.ini")
fv2d.run(inifile=f"{problem_name}_5w_euler.ini")
fv2d.run(inifile=f"{problem_name}_euler.ini")
```


```python
ini_file = IniFile(home/"athena/inputs/mhd/athinput.rj2a", athena_fmt=True)
ini_file.set_param("mesh", "nx1", 512)
ini_file.set_param("time", "cfl_number", 0.4)
ini_file.set_param("time", "tlim", 0.2)
ini_file.set_param("mesh", "x1max", 1.1)
ini_file.set_param("mesh", "x1min", 0.0)
ini_file.set_param("problem", "xshock", 0.55) # position de l'interface initiale
b0 = 1/np.sqrt(4*np.pi)
ini_file.set_param("problem", "bxl", f"{b0*4:.16f}") # athena prend b0*2 pour Bx
ini_file.set_param("problem", "bxr", f"{b0*4:.16f}")
ini_file.set_param("job", "problem_id", "DaiWoodward")
ini_file.write("athinput.rj2a")
```


```python
athena = AthenaCode(home/"athena")
athena.compile(ini_file)
athena.run(inifile="athinput.rj2a")
```

### Data Analysis


```python
# hlld + RK2 Data
fv2d_data_path = Path("fv2d_output")
fv2d_data = Fv2DH5(fv2d_data_path/f"run_{problem_name}_dc.h5", reshape=True)
fv2d_data_5w = Fv2DH5(fv2d_data_path/f"run_{problem_name}_5w.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_5we = Fv2DH5(fv2d_data_path/f"run_{problem_name}_5w_euler.h5", reshape=True) 
fv2d_data_e = Fv2DH5(fv2d_data_path/f"run_{problem_name}_euler.h5", reshape=True) 
fv2d_data_nodc = Fv2DH5(fv2d_data_path/f"run_{problem_name}_nodc.h5", reshape=True) 
```

![Shu-Osher Density Profile](imgs/shu_osher_rho.png)    
![Shu-Osher Pressure profile](imgs/shu_osher_p.png)    
![Shu-Osher x-velocity profile](imgs/shu_osher_u.png)
![Shu-Osher y-velocity profile](imgs/shu_osher_v.png)
![Shu-Osher y-magnetic field profile](imgs/shu_osher_By.png)
