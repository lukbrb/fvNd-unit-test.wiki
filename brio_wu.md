# Brio-Wu

Avec ce premier problème nous souhaitons tester les solveurs `hlld` et `fivewaves` de `fv2d`, et les comparer au solveur hlld d'Athena++. 
Mis à part les solveurs, nous utiliserons une grille de 512 points et une CFL de 0,4. La reconstruction spatiale utilisée par défaut sera une _PLM_, combinée à un schéma temporel _Runge-Kutta_ d'ordre 2. On note que la divergence de $\vec{B}$ ne pose pas de problème en 1D et ne sera pas étudiée ici.

## Mise en place

Dans un premier temps, nous mettons en place les différentes configurations nécessaires pour comparer nos tests. Ceci est fait à l'aide du module `Python` `datahandler.py` qui a été codé à cet effet, pour être utilisé principalement dans un Notebook. Ce module permet de gérer trois étapes principales de mise en place des simulations :
1. **La compilation** : le module permet de compiler le code source en passant dans le constructeur le chemin de base du code. il est nécessaire de passer en argument le fichier `.ini`car celui-ci est nécessaire pour Athena++, qui s'adapte au contenu de ce fichier lors de la compilation (pour choisir le bon solveur notamment).
2. **La gestion des paramètres** : L'ouverture, la manipulation et la génération d'un fichier de paramètres `.ini`, afin de pouvoir spécifier les paramères voulus directement depuis le Notebook.
3. **Le _run_** : le lancement du code


```python
from datahandler import Fv2dCode, AthenaCode
from pathlib import Path
home = Path().home() / "Documents"
```

Les étapes décrites ci-dessus se retrouvent aisément dans le code. Nous instancions dans un premier temps la classe `Fv2dCode`, qui abstrait la structure du code source, puis nous manipulons son attribut `ini_file` afin de modifier les paramètres du _run_ à suivre. Une fois ces paramètres modifiés, ils sont écrits dans le dossier courant. Le fichier `.ini` originel n'est donc pas modifié mais copié, avec de nouveaux paramètres. Finalement, nous compilons le code, avant de le lancer en passant en argument le nouveau fichier de paramètres.

```python
fv2dhlld = Fv2dCode(ini_file=home/"fv2d/settings/mhd_sod_x.ini", base_path=home/"fv2d")
fv2dhlld.ini_file.set_param("mesh", "Nx", 512)
fv2dhlld.ini_file.set_param("solvers", "riemann_solver", "hlld")
fv2dhlld.ini_file.set_param("solvers", "CFL", 0.4)
fv2dhlld.ini_file.set_param("physics", "gamma0", 2.0)
fv2dhlld.ini_file.write("brio_wu.ini")
fv2dhlld.compile()
fv2dhlld.run(inifile="brio_wu.ini")

```
Cette opération est répetée pour différentes configurations. Ci-dessus nous prenons un solveur `HLLD`, tandis qu'en dessous nous passons au solveur dit _Cinq Ondes_. 

```python
fv2d5w = Fv2dCode(ini_file=home/"fv2d/settings/mhd_sod_x.ini", base_path=home/"fv2d")
fv2d5w.ini_file.set_param("mesh", "Nx", 512)
fv2d5w.ini_file.set_param("solvers", "riemann_solver", "fivewaves")
fv2d5w.ini_file.set_param("solvers", "CFL", 0.4)
fv2d5w.ini_file.set_param("physics", "gamma0", 2.0)
fv2d5w.ini_file.write("brio_wu_5w.ini")
# fv2d5w.compile() . NOTE that fv2d does not need to be recompiled 
fv2d5w.run(inifile="brio_wu_5w.ini")
```

Ici nous prenons les mêmes solveurs que précedemment mais en choissant maintenant un schéma temporel de type Euler (explicit).
```python
fv2d5we = Fv2dCode(ini_file=home/"fv2d/settings/mhd_sod_x.ini", base_path=home/"fv2d")
fv2d5we.ini_file.set_param("mesh", "Nx", 512)
fv2d5we.ini_file.set_param("solvers", "riemann_solver", "fivewaves")
fv2d5we.ini_file.set_param("solvers", "time_stepping", "euler")
fv2d5we.ini_file.set_param("solvers", "CFL", 0.4)
fv2d5we.ini_file.set_param("physics", "gamma0", 2.0)
fv2d5we.ini_file.write("brio_wu_5w_euler.ini")
fv2d5we.run(inifile="brio_wu_5w_euler.ini")

fv2de = Fv2dCode(ini_file=home/"fv2d/settings/mhd_sod_x.ini", base_path=home/"fv2d")
fv2de.ini_file.set_param("mesh", "Nx", 512)
fv2de.ini_file.set_param("solvers", "riemann_solver", "hlld")
fv2de.ini_file.set_param("solvers", "time_stepping", "euler")
fv2de.ini_file.set_param("solvers", "CFL", 0.4)
fv2de.ini_file.set_param("physics", "gamma0", 2.0)
fv2de.ini_file.write("brio_wu_euler.ini")
fv2de.run(inifile="brio_wu_euler.ini")
```

La procédure est similaire pour le code de référence, les différences de mise en place étant cachées dans l'abstraction de la classe `AthenaCode`.

```python
athena = AthenaCode(home/"athena/inputs/mhd/athinput.bw", home/"athena")
athena.ini_file.set_param("mesh", "nx1", 512)
athena.ini_file.set_param("time", "cfl_number", 0.4)
athena.ini_file.set_param("time", "tlim", 0.2)
athena.ini_file.write("athinput.bw")
athena.compile()
athena.run(inifile="athinput.bw")
```


## Analyse des données

D'autre part, `datahandler.py` fournit deux `dataclasses` Python permettant de manipuler les données d'Athena et de fv2d.

```python
import numpy as np
import matplotlib.pyplot as plt
from datahandler import AthenaTabular, Fv2DH5
from pathlib import Path
```

Par défaut, Athena écrit tous les résultats dans des fichiers `.tab`. Nous choissions le dernier fichier puisque c'est le dernier pas de temps qui nous intéresse
```python
athena_data_path = Path("athena_output")
athena_data_file = list(sorted(athena_data_path.glob("*.tab")))[-1]
athena_data = AthenaTabular(athena_data_file)
athena_data.rescale() # by default on this test, the domain on AThena is [-0.5, 0.5] and on fv2d is [0, 1]
```


```python
fv2d_data_path = Path("fv2d_output")
# hlld + RK2 Data
fv2d_data = Fv2DH5(fv2d_data_path/"run_brio_wu.h5", reshape=True)
fv2d_data_5w = Fv2DH5(fv2d_data_path/"run_brio_wu_5w.h5", reshape=True)
# Rescale because fv2d outputs are 2D; we select only a slice along x
fv2d_data_5we = Fv2DH5(fv2d_data_path/"run_brio_wu_5w_euler.h5", reshape=True)
fv2d_data_e = Fv2DH5(fv2d_data_path/"run_brio_wu_euler.h5", reshape=True)
```


Nous traçons les résultats obtenus pour les différentes solveurs, en utilisant dans chaque cas une $CFL=0.4$, $N_x=512$ et $t_{fin}=2.0$.

    
![Brio and Wu Test density profile at t=0.2](imgs/brio_wu_rho.png)
![Brio and Wu Test pressure profile at t=0.2](imgs/brio_wu_p.png)
![Brio and Wu Test x-velocity profile at t=0.2](imgs/brio_wu_vx.png)
![Brio and Wu Test y-velocity profile at t=0.2](imgs/brio_wu_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu_By.png)
    

### Analyse d'erreurs


Ci-dessous nous traçons les erreurs absolues des solveurs fv2d par rapport à la solution de référence donnée par Athena++. Sont également données les normes $L_2$.

![Absolute error on the density profile at t=0.2](imgs/brio_wu_err_rho.png)
![Brio and Wu Test pressure profile at t=0.2](imgs/brio_wu_err_p.png)
![Brio and Wu Test x-velocity profile at t=0.2](imgs/brio_wu_err_vx.png)
![Brio and Wu Test y-velocity profile at t=0.2](imgs/brio_wu_err_vy.png)
![Brio and Wu Test B_y profile at t=0.2](imgs/brio_wu_err_By.png)

Finalement, nous regardons la convergence de nos solveurs en fonction du nombre de cellules. Sont tracés ici les résultats obtenus pour $\rho$ avec les solveurs **HLLD** et **Cinq Ondes** et, $N_x = (32, 64, 128, 256, 512)$. Nous avons aussi fait varier le schéma temporel.

![Brio and Wu Test Error Convergence](imgs/brio_wu_errconv_rho.png)
