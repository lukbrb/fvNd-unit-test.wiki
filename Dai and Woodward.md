## Day and Woodward

Avec ce problème nous étudions les solveurs `hlld` et `fivewaves` de `fv2d`, et les comparons au solveur `hlld` de Athena++, combiné à un intégrateur Van Leer de second ordre. Mis à part les solveurs, nous utiliserons une grille de 512 points et une CFL de 0,4. La reconstruction spatiale utilisée par défaut sera une _PLM_, combinée à un schéma temporel _Runge-Kutta_ d'ordre 2. On note que la divergence de $\vec{B}$ ne pose pas de problème en 1D et ne sera pas étudiée ici.
```
    const real_t B0 = 1.0 / std::sqrt(4 * M_PI);

    if (x < midbox) {
      Q(j, i, IR) = 1.08;
      Q(j, i, IU) = 1.2;
      Q(j, i, IV) = 0.01;
      Q(j, i, IW) = 0.5;
      Q(j, i, IP) = 0.95;
      Q(j, i, IBX) = B0 * 4.0;
      Q(j, i, IBY) = B0 * 3.6;
      Q(j, i, IBZ) = B0 * 2.0;
    }
    else {
      Q(j, i, IR) = 1.0;
      Q(j, i, IU) = 0.0;
      Q(j, i, IV) = 0.0;
      Q(j, i, IW) = 0.0;
      Q(j, i, IP) = 1.0;
      Q(j, i, IBX) = B0 * 4.0;
      Q(j, i, IBY) = B0 * 4.0;
      Q(j, i, IBZ) = B0 * 2.0;
    }
```


```python
print(b0*4)
print(b0*3.6)
print(b0*2)
```

    1.1283791670955126
    1.0155412503859613
    0.5641895835477563


### Problem Set Up


```python
from datahandler import Fv2dCode, AthenaCode, IniFile
from pathlib import Path
home = Path().home() / "Documents"
```


```python
problem_name = "dai_woodward"
```


```python
ini_file = IniFile(home/f"fv2d/settings/{problem_name}.ini")
ini_file.set_param("mesh", "Nx", 512)
ini_file.set_param("mesh", "Ny", 10)
ini_file.set_param("solvers", "CFL", 0.4)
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
ini_file.write(f"{problem_name}_5w_euler.ini")

# HLLD solver + Euler time stepping
ini_file.set_param("solvers", "riemann_solver", "hlld")
ini_file.set_param("solvers", "time_stepping", "euler")
ini_file.set_param("solvers", "div_cleaning", "none")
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
fv2d_data = Fv2DH5(fv2d_data_path/f"run_{problem_name}_dc.h5", reshape=True)
fv2d_data_5w = Fv2DH5(fv2d_data_path/f"run_{problem_name}_5w.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_5we = Fv2DH5(fv2d_data_path/f"run_{problem_name}_5w_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_e = Fv2DH5(fv2d_data_path/f"run_{problem_name}_euler.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
fv2d_data_nodc = Fv2DH5(fv2d_data_path/f"run_{problem_name}_nodc.h5", reshape=True) # fv2d outputs are 2D; we select only a slice along x
```


```python
save = True
plot_attrs("rho", longname=r"$\rho$", savetowiki=save)
plot_attrs("u", longname=r"$v_x$", savetowiki=save)
plot_attrs("v", longname=r"$v_y$", savetowiki=save)
plot_attrs("w", longname=r"$v_z$", savetowiki=save)
plot_attrs("p", longname=r"$P$", savetowiki=save)
#plot_attrs("Bx", longname=r"$B_x$", savetowiki=save)
plot_attrs("By", longname=r"$B_y$", savetowiki=save)
plot_attrs("Bz", longname=r"$B_z$", savetowiki=save)
```


    
![Dai Woodward Density Profile](imgs/dai_woodward_rho.png)    
![Dai and Woodward Pressure profile](imgs/dai_woodward_p.png)    
![Dai and Woodward x-velocity profile](imgs/dai_woodward_u.png)
![Dai and Woodward y-velocity profile](imgs/dai_woodward_v.png)
![Dai and Woodward z-velocity profile](imgs/dai_woodward_w.png)
![Dai and Woodward y-magnetic field profile](imgs/dai_woodward_By.png)
![Dai and Woodward z-magnetic field profile](imgs/dai_woodward_Bz.png)


### Error Analysis


```python
save = True
plot_error("rho", longname=r"$\rho$", error_type=absolute_error, savetowiki=save)
plot_error("u", longname=r"$v_x$", error_type=absolute_error, savetowiki=save)
plot_error("v", longname=r"$v_y$", error_type=absolute_error, savetowiki=save)
plot_error("w", longname=r"$v_z$", error_type=absolute_error, savetowiki=save)
plot_error("p", longname=r"$P$", error_type=absolute_error, savetowiki=save)
plot_error("By", longname=r"$B_y$", error_type=absolute_error, savetowiki=save)
plot_error("By", longname=r"$B_y$", error_type=absolute_error, savetowiki=save)
```

![Dai Woodward Density Profile](imgs/dai_woodward_err_rho.png)    
![Dai and Woodward Pressure profile](imgs/dai_woodward_err_p.png)    
![Dai and Woodward x-velocity profile](imgs/dai_woodward_err_u.png)
![Dai and Woodward y-velocity profile](imgs/dai_woodward_err_v.png)
![Dai and Woodward z-velocity profile](imgs/dai_woodward_err_w.png)
![Dai and Woodward y-magnetic field profile](imgs/dai_woodward_err_By.png)
![Dai and Woodward z-magnetic field profile](imgs/dai_woodward_err_Bz.png)

### Convergence Analysis

Le but est ici de tester la convergence de nos différents solveurs selon la taille du maillage, i.e. le nombre de cellules. Nous choissisons de tester chaque solveurs pour les valeurs suivantes $Nx=32, 64, 128 , 256, 512$


```python
from datahandler import Fv2dCode, IniFile, AthenaCode
from pathlib import Path
home = Path().home() / "Documents"
```


```python
# generate all the ini_files for the different tests
original_ini = home/f"fv2d/settings/{problem_name}.ini"
athena_ini = home/"athena/inputs/mhd/athinput.rj2a"
for i in range(5, 10):
    at_ini = IniFile(athena_ini, athena_fmt=True)
    at_ini.set_param("mesh", "nx1", 2**i)
    at_ini.set_param("time", "cfl_number", 0.4)
    at_ini.set_param("time", "tlim", 0.2)
    at_ini.set_param("mesh", "x1max", 1.1)
    at_ini.set_param("mesh", "x1min", 0.0)
    at_ini.set_param("problem", "xshock", 0.55) # position de l'interface initiale
    b0 = 1/np.sqrt(4*np.pi)
    at_ini.set_param("problem", "bxl", f"{b0*4:.16f}") # athena prend b0*2 pour Bx
    at_ini.set_param("problem", "bxr", f"{b0*4:.16f}")
    at_ini.set_param("job", "problem_id", "DaiWoodward")
    at_ini.write(f"athinput_{2**i:04d}.rj2a")
    for solver in ["hlld", "fivewaves"]:
        for time_stepping in ["RK2", "euler"]:
            new_ini = f"{problem_name}_{2**i:04d}_{solver}_{time_stepping}.ini"
            ini = IniFile(original_ini)
            ini.set_param("mesh", "Nx", 2**i)
            ini.set_param("mesh", "Ny", 1)
            ini.set_param("solvers", "riemann_solver", solver)
            ini.set_param("solvers", "time_stepping", time_stepping)
            ini.set_param("solvers", "div_cleaning", "none")
            ini.set_param("solvers", "CFL", 0.4)
            ini.set_param("physics", "gamma0", 5/3)
            ini.write(new_ini)
```


```python
# Here we assume (we know) that the fv2d code is already compiled
# and that the athena code is already compiled
ath_output = Path('athena_output')
for item in Path().glob("athinput_*.rj2a"):
    athena = AthenaCode(home/"athena")
    this_output = ath_output / item.stem.replace("athinput_", "")
    this_output.mkdir(exist_ok=True, parents=True)
    athena.run(inifile=item.name, destination=this_output)
```


```python
fv2d = Fv2dCode(base_path=home/"fv2d")
# fv2d.compile()
fv2d_output = Path('fv2d_output')
files = list(sorted(Path().glob(f"{problem_name}_*.ini")))
for i, item in enumerate(files):
    nx = item.stem.split("_")[2]
    this_output = fv2d_output / nx
    this_output.mkdir(exist_ok=True, parents=True)
    fv2d.run(inifile=item.name, destination=this_output)
```


```python
from datahandler import Fv2DH5, AthenaTabular
import numpy as np
import matplotlib.pyplot as plt
```


```python
athena_data = {}
fv2d_data = {}
errors = {"-".join(algo.split('_')[:-1]): [] for algo in fv2d_data}
for i in range(5, 10):
    dirname = Path("athena_output") / f"{2**i:04d}"
    item = list(sorted(dirname.glob("*.tab")))[-1]
    athena_data[f"{2**i:04d}"] = AthenaTabular(item)
    athena_data[f"{2**i:04d}"].rescale() # by default on AThena is [-0.5, 0.5] and on fv2d is [0, 1]
    item = list(sorted(Path(f"fv2d_output/{2**i:04d}").glob("*.h5")))
    fv2d_data[f"{2**i:04d}"] = [(str(it.stem), Fv2DH5(it, reshape=True)) for it in item]
```


```python
errors = {"-".join(algo[0].split('_')[-2:]):[] for algo in list(fv2d_data.values())[0]}
for i in range(5, 10):
    nx = f"{2**i:04d}"
    for algo, val in fv2d_data[nx]:
        algo = "-".join(algo.split('_')[-2:]) # on veut rassembler les algo
        err = np.linalg.norm(val.rho - athena_data[nx].rho, ord=2)/int(nx)
        print(f"error {algo} = {err:.2e}")
        errors[algo].append(err)
```

![Convergence of the error compared to the Athena Solution](imgs/dai_woodward_errconv_rho.png)
