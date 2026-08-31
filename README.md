# Code for: SD-BO: A Sequential‑Design‑Enhanced Framework for Bayesian Optimization

This repository contains the code necessary to reproduce all numerical experiments reported in the manuscript "SD-BO: A Sequential‑Design‑Enhanced Framework for Bayesian Optimization".



## System Requirements

- **R**: Version 4.5.2 with the following packages: 

library(DiceKriging)   # Gaussian process modeling and Kriging

library(lhs)           # Latin hypercube sampling (maximinLHS)

library(GenSA)         # generalized simulated annealing for global optimization

library(parallel)      # parallel computing support

library(doParallel)    # parallel backend for foreach

library(foreach)       # parallel loop construct

library(plgp)   


- **Matlab**: Version 2025b with the following toolbox: 

Navigation Toolbox

Antenna Toolbox



## File Structure

The repository is organized as follows:
/Supplementary Material_Code/
├── HEI/                                               # Folder required for R simulations
│
├── Fig_5_BFOV/                                        # Scripts for Figure 5
│
├── RS_EN_Mmlhd/                                       # R simulation for RS criterion: RS_EN_Mmlhd_comparison.R 
│
├── SD-EI/
│   ├── Matlabcode/
│   │   ├── Fig_7/                                     # Case 1: Main_RRT_Star_Optimization.m
│   │   │
│   │   └── Fig_9/                                     # Case 2: Main_Surrogate_Based_Optimization.m
│   │
│   └── Rcode/
│       ├── Fig_3_BFOV/                                # Scripts for Figure 3 and Figure 4
│       │
│       └── Table_2_TIME/                              # Scripts for Table 2
│
└── README.md



## Workflow details


### 1. Setting Up the R Environment (Simulation Study)
The R scripts generate the simulation results presented in **Section 5** and **Supplementary Material S4**.

- The file names of the R scripts correspond directly to the specific simulation cases in the paper. 
- **Critical Step**: Before running any R script in the Fig_3_BFOV or Fig_5_BFOV folders, modify the HEI_path variable at the top of each script to point to the absolute path of the HEI folder on your machine.



### 2. Running the MATLAB Environment (Case Study)
The MATLAB scripts reproduce the real-world application cases described in **Section 6**.

- **Folder**: Navigate to the respective case study folder:
  - Case 1: `Supplementary Material_Code\SD-EI\Matlabcode\Fig_7` → run `Main_RRT_Star_Optimization.m`
  - Case 2: `Supplementary Material_Code\SD-EI\Matlabcode\Fig_9` → run `Main_Surrogate_Based_Optimization.m`
- **Toolbox Verification**: Before execution, verify that both the **Navigation Toolbox** and **Antenna Toolbox** are correctly installed by typing `ver` in the MATLAB command window.
- **Execution**: In the MATLAB command window, change the current folder to the target case directory.
- The scripts will automatically generate the BFOV plots reported for each case.



