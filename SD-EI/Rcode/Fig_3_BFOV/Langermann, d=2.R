# =============================================================================
# Parallelised Benchmarking of Bayesian Optimization Methods
# =============================================================================
#
# This script performs a comparison of several
# Bayesian optimization methods for sequential black-box optimization.  
# The objective is to minimise the test function defined within. 
# We compare six methods:
#   1. EI          
#   2. Greedy-EGO  
#   3. ELG-EGO     
#   4. RLG-EGO     
#   5. AELG-EGO    
#   6. HEI-EGO     
#
# Each method starts from the same space‑filling initial design (MaxEnt) and
# sequentially queries the black box 100 evaluations.  All methods use a Gaussian
# Process surrogate with a Matérn 5/2 kernel and a small nugget.  Internal
# acquisition maximisation is carried out by the GenSA global optimizer.
#
# Parallelisation:
#   The 50 independent replications are distributed over 50 CPU cores
#   using the `parallel`/`doParallel`/`foreach` framework.  Each worker
#   sources the required helper scripts (BO.R, generate_trend.R, model.R,
#   model_select.R, solver.R) and loads the necessary packages.
#
# Output:
#   For each replication, the cumulative minimum function value is recorded
#   at every sequential step.  Results are aggregated into 100×50 matrices and
#   then visualised as average progress curves (average Best Feasible Objective
#   Value vs. number of evaluations).
#
# =============================================================================

gc()
# Load required packages
#install.packages("DiceKriging")
library(DiceKriging)
#install.packages("lhs")
library(lhs) 
#install.packages("GenSA")
library(GenSA) 
#install.packages("parallel")
library(parallel)
#install.packages("doParallel")
library(doParallel)
#install.packages("foreach")
library(foreach)
#install.packages("plgp")
library(plgp)

### Load HEI source files ###

HEI_path <- "Yourworkpath"
setwd(HEI_path)
source("BO.R")
source("generate_trend.R")
source("model.R")
source("model_select.R")
source("solver.R")

num_cores <- 50


# Initialize parameters
a <- num_cores  			# Number of independent runs
dim <- 2  				# Dimensionality
lb <- rep(0, dim)
ub <- rep(10, dim)
Lr_max <- 0.2

n_ini <- 10*dim 			#Number of initial experiments
m <- 100    			#Number of sequential experiments
epoch <- 10 			#Number of warm restarts (epochs)
prob_fixed_greedy <- 0.1 	#Exploration probability for fixed greedy algorithm
beta <- 0.01 
   



test_function <- function(xx, r=5){
	dim<-2
      cvec <- c(1,2,5,2,3)
      A <- matrix(c(3,5,5,2,2,1,1,4,7,9),5,2,byrow=TRUE)
  
  xxmat <- matrix(rep(xx,times=r), r, dim, byrow=TRUE)    
  inner <- rowSums((xxmat-A[,1:dim])^2)	
  outer <- sum(cvec * exp(-inner/pi) * cos(pi*inner))
  y <- outer
  return(y)
}


# Utility functions
EI_value <- function(x, model, y_best) {
  pred <- predict(model, newdata = matrix(x, nrow=1), type = "UK")  
  mu <- pred$mean
  sigma <- pred$sd
  imp <- y_best - mu
  return(imp*pnorm(imp/sigma) + sigma*dnorm(imp/sigma))
}

NEI_value <- function(x, model, y_best) {
  -EI_value(x, model, y_best)
}


matern5_2_kernel <- function(s1, s2, theta) {
  r <- sqrt(sum((s1 - s2)^2 / theta^2))
  sqrt5 <- sqrt(5)
  (1 + sqrt5 * r + (5/3) * r^2) * exp(-sqrt5 * r)
}


K_matrix <- function(design, theta) {
  scaled_design <- sweep(design, 2, theta, "/")
  dist_mat <- as.matrix(dist(scaled_design))
  r <- dist_mat
  K <- (1 + sqrt(5) * r + (5 / 3) * r^2) * exp(-sqrt(5) * r)
  diag(K) <- 1
  K
}

k_vector <- function(x_sample, design_seq, theta) {
  diff <- sweep(design_seq, 2, x_sample, "-") / theta
  r <- sqrt(rowSums(diff^2))
  (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r)
}

EN <- function(x_sample, design_seq, K, theta) {
  k_vec <- k_vector(x_sample, design_seq, theta)
  crossprod(k_vec, solve(K) %*% k_vec)
}

RS <- function(x_sample, design_seq, theta) {
  diff <- sweep(design_seq, 2, x_sample, "-") / theta
  r <- sqrt(rowSums(diff^2))
  k_vals <- (1 + sqrt(5)*r + (5/3)*r^2) * exp(-sqrt(5)*r)
  sum(k_vals^2)
}

is_invertible <- function(mat, tol = 1e-6) {
  abs(det(mat)) >= tol
}

LCB_value <- function(x, model, kappa = qnorm(0.95)) {
  pred <- predict(model, newdata = matrix(x, nrow = 1), type = "UK")
  pred$mean - kappa * pred$sd
}

# Define cosine annealing warm restarts function
cosine_annealing_warm_restarts <- function(step, lr_max, lr_min, T_0, T_mult) {
  start_step <- 0
  current_T <- T_0
  cycle_index <- 0
  restart_points <- integer(0)
  
  while (start_step <= step) {
    if (step < start_step + current_T) {
      steps_in_cycle <- step - start_step
      cos_value <- cos(pi * steps_in_cycle / current_T)
      lr <- lr_min + 0.5 * (lr_max - lr_min) * (1 + cos_value)
      return(lr)
    }
    
    if (start_step > 0) {
      restart_points <- c(restart_points, start_step)
    }
    
    start_step <- start_step + current_T
    cycle_index <- cycle_index + 1
    current_T <- T_0 * (T_mult)^cycle_index
  }
}

maxent <- function(n, dim, theta=0.1, g=0.01, T_iter=50000){

	if(length(theta) == 1) theta <- rep(theta, dim)
	X <- matrix(runif(n*dim), ncol=dim)
	K <- covar.sep(X, d=theta, g=g)
	ldetK <- determinant(K, logarithm=TRUE)$modulus
	for(t in 1:T_iter) {
		row <- sample(1:n, 1)
		xold <- X[row,]
		X[row,] <- runif(dim)
		Kprime <- covar.sep(X, d=theta, g=g)
		ldetKprime <- determinant(Kprime, logarithm=TRUE)$modulus
		if(ldetKprime > ldetK) { ldetK <- ldetKprime
		} else { X[row,] <- xold }
	}
	return(X)
}


# Set up parallel backend
cl <- makeCluster(num_cores)
registerDoParallel(cl)

clusterExport(cl, c("HEI_path", "test_function", "EI_value", "NEI_value", "matern5_2_kernel", 
                   "K_matrix", "EN", "RS", "is_invertible", "LCB_value", "cosine_annealing_warm_restarts",
                   "lb", "ub", "dim", "n_ini", "m", "epoch", "prob_fixed_greedy", "beta", "Lr_max", 
                   "km", "predict", "GenSA", "randomLHS", 
                   "maximinLHS","maxent"))

# Load necessary packages on all worker processes
clusterEvalQ(cl, {
  library(DiceKriging)
  library(lhs)
  library(GenSA)
  library(plgp)
  setwd(HEI_path)
  source("BO.R")
  source("generate_trend.R")
  source("model.R")
  source("model_select.R")
  source("solver.R")
})
#-------------------------------Execute parallel computation--------------------------------

results <- foreach(j = 1:a, .packages = c("DiceKriging", "lhs", "GenSA", "plgp"), 
                   .combine = "list", .multicombine = TRUE) %dopar% {
  
  gc()
  
  y_min_EI <- numeric(m)
  
  y_min_greed <- numeric(m)
  
  y_min_entropygreed <- numeric(m)
  
  y_min_entropygreed_impove <- numeric(m)
  
  y_min_RS <- numeric(m)
  
  y_min_HEI <- numeric(m)
  
  design_ini <- maxent(n_ini, dim) * (ub - lb) + lb
  y_ini <- apply(design_ini, 1, test_function)
  
  base_seed <- 2026
  task_seed <- base_seed + j * 1000

#---------------------------------- HEI method ---------------------------------------
  set.seed(task_seed)
  design_seq_HEI <- design_ini
  colnames(design_seq_HEI) <- sprintf("x%s", 1:dim)   
  y_seq_HEI <- y_ini

  	res_hei <- easyHEI(
    		method        = "HEI_WEAK",
    		r             = n_ini / dim,                     
    		d             = dim,
    		data          = list(x = design_seq_HEI, y = matrix(y_seq_HEI, ncol = 1)),  
    		low           = lb,
    		up            = ub,
    		tot           = n_ini + m,              
    		f             = test_function,
    		model_select  = FALSE,
    		tre           = "y~1",
    		nugget        = 1e-6,
    		cov_type      = "matern5_2",
		lower         = rep(0.01, dim)
  		)
  	cum_best_all <- cummin(res_hei$data$y)                     
  	y_min_HEI <- cum_best_all[(n_ini+1):(n_ini+m)]             




#---------------------------------- EI method ---------------------------------------
  set.seed(task_seed)
  design_seq_EI <- design_ini
  y_seq_EI <- y_ini
  k <- 0
  
  while (k < m) {
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_EI, response = y_seq_EI, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skip this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      out <- GenSA(lower = lb, upper = ub, 
                   fn = function(x) NEI_value(x, model = GP_seq, y_best = min(y_seq_EI)),
                   control = list(maxit = 5000, nb.stop.improvement = 500))
      x_best_GSA <- out$par
      y_best_GSA <- test_function(x_best_GSA)
      
      design_seq_EI <- rbind(design_seq_EI, x_best_GSA)
      y_seq_EI <- c(y_seq_EI, y_best_GSA)
      y_min_EI[k+1] <- min(y_seq_EI)
    k <- k + 1
  }
  
#-------------------------------------- Greed method -----------------------------------
  set.seed(task_seed)
  design_seq_greed <- design_ini
  y_seq_greed <- y_ini
  k <- 0
  
  while (k < m) {
      u <- prob_fixed_greedy
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_greed, response = y_seq_greed, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skip this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      prob <- runif(1, 0, 1)
      if (prob < u) {
        x_best_GSA <- runif(dim, min = lb, max = ub)
        y_best_GSA <- test_function(x_best_GSA)
      } else {
        out <- GenSA(lower = lb, upper = ub, 
                     fn = function(x) NEI_value(x, model = GP_seq, y_best = min(y_seq_greed)),
                     control = list(maxit = 5000, nb.stop.improvement = 500))
        x_best_GSA <- out$par
        y_best_GSA <- test_function(x_best_GSA)
      }
      
      design_seq_greed <- rbind(design_seq_greed, x_best_GSA)
      y_seq_greed <- c(y_seq_greed, y_best_GSA)
      y_min_greed[k+1] <- min(y_seq_greed)
    k <- k + 1
  }

#---------------------------------ELG method---------------------------------------
  set.seed(task_seed)
  design_seq_entropygreed <- design_ini
  y_seq_entropygreed <- y_ini
  k <- 0
  while (k < m) {
      u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m/epoch, 1)
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_entropygreed, response = y_seq_entropygreed, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skip this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      prob <- runif(1, 0, 1)
      theta_seq <- GP_seq@covariance@range.val
      
      if (prob < u) {
        K <- K_matrix(design_seq_entropygreed, theta_seq)
        
        if (is_invertible(K)) {
          out <- GenSA(
            lower = lb,
            upper = ub,
            fn = function(x) EN(x, design_seq_entropygreed, K, theta_seq),
            control = list(maxit = 5000, nb.stop.improvement = 500)
          )
        } else {
          diag(K) <- diag(K) + 1e-6
          out <- GenSA(
            lower = lb,
            upper = ub,
            fn = function(x) EN(x, design_seq_entropygreed, K, theta_seq),
            control = list(maxit = 5000, nb.stop.improvement = 500)
          )
        }
      } else {
        y_best <- min(y_seq_entropygreed)
        out <- GenSA(
          lower = lb,
          upper = ub,
          fn = function(x) NEI_value(x, GP_seq, y_best),
          control = list(maxit = 5000, nb.stop.improvement = 500)
        )
      }
      
      design_seq_entropygreed <- rbind(design_seq_entropygreed, out$par)
      y_seq_entropygreed <- c(y_seq_entropygreed, test_function(out$par))
      y_min_entropygreed[k+1] <- min(y_seq_entropygreed)
    k <- k + 1
  }
    
# ----------------------------------RLG method----------------------------------------
  set.seed(task_seed)
  design_seq_RS <- design_ini
  y_seq_RS <- y_ini
  k <- 0
  
  while (k < m) {
      u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m/epoch, 1)
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_RS, response = y_seq_RS, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skip this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      prob <- runif(1, 0, 1)
      theta_seq <- GP_seq@covariance@range.val
      
      if (prob < u) {
        out <- GenSA(
          lower = lb,
          upper = ub,
          fn = function(x) RS(x, design_seq_RS, theta_seq),
          control = list(maxit = 5000, nb.stop.improvement = 500)
        )
      } else {
        y_best <- min(y_seq_RS)
        out <- GenSA(
          lower = lb,
          upper = ub,
          fn = function(x) NEI_value(x, GP_seq, y_best),
          control = list(maxit = 5000, nb.stop.improvement = 500)
        )
      }
      
      design_seq_RS <- rbind(design_seq_RS, out$par)
      y_seq_RS <- c(y_seq_RS, test_function(out$par))
      y_min_RS[k+1] <- min(y_seq_RS)
    k <- k + 1
  }

#---------------------------------AELG method---------------------------------------
set.seed(task_seed)
design_seq_entropygreed_impove <- design_ini
y_seq_entropygreed_impove <- y_ini

ei_history <- c()          
first20_ei <- c()          
stagnation_threshold <- NULL
use_2sigma_method <- FALSE       

k <- 0
while (k < m) {
  
  # 1. Fit Gaussian process model
  GP_seq <- tryCatch({
    km(formula = ~1, design = design_seq_entropygreed_impove, response = y_seq_entropygreed_impove,
       covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
  }, error = function(e) {
    cat("GP model fitting failed, skip this iteration.\n")
    return(NULL)
  })
  if (is.null(GP_seq)) break
  
  y_best <- min(y_seq_entropygreed_impove)
  
  # 2. Find candidate point and its EI value using EI criterion
  out_ei <- GenSA(
    lower = lb, upper = ub,
    fn = function(x) NEI_value(x, GP_seq, y_best),
    control = list(maxit = 5000, nb.stop.improvement = 500)
  )
  ei_candidate <- -out_ei$value   
  x_candidate  <- out_ei$par
  
  # ======================= Select new point based on mode =======================
  if (!use_2sigma_method) {
    # ---------- Phase 1: Switch based on LCB (early stage) ----------
    lcb_val <- LCB_value(x_candidate, GP_seq, kappa = qnorm(0.95))
    
    if (lcb_val < y_best - beta * abs(y_best)) {
      x_new <- x_candidate
      ei_new <- ei_candidate
    } else {
      theta_seq <- GP_seq@covariance@range.val
      K <- K_matrix(design_seq_entropygreed_impove, theta_seq)
      if (!is_invertible(K)) diag(K) <- diag(K) + 1e-6
      
      out_en <- GenSA(
        lower = lb, upper = ub,
        fn = function(x) EN(x, design_seq_entropygreed_impove, K, theta_seq),
        control = list(maxit = 5000, nb.stop.improvement = 500)
      )
      x_new <- out_en$par
      ei_new <- EI_value(x_new, GP_seq, y_best)
    }
  } else {
    # ---------- Phase 2: Switch based on 2-sigma lower bound of recent 10 EI values ----------
        recent_ei <- tail(ei_history, 10)
        mean_recent <- mean(recent_ei)
        sd_recent <- sd(recent_ei)
        
        if (ei_candidate < mean_recent - 2 * sd_recent) {
            theta_seq <- GP_seq@covariance@range.val
            K <- K_matrix(design_seq_entropygreed_impove, theta_seq)
            if (!is_invertible(K)) diag(K) <- diag(K) + 1e-6
            
            out_en <- GenSA(
                lower = lb, upper = ub,
                fn = function(x) EN(x, design_seq_entropygreed_impove, K, theta_seq),
                control = list(maxit = 5000, nb.stop.improvement = 500)
            )
            x_new <- out_en$par
            ei_new <- EI_value(x_new, GP_seq, y_best)
        } else {
            x_new <- x_candidate
            ei_new <- ei_candidate
        }
}
  
  # ----------------- Collect first 20 actual trial EI, compute stagnation threshold -----------------
  if (length(first20_ei) < 20) {
  	first20_ei <- c(first20_ei, ei_new)
  if (length(first20_ei) == 20) {
    stagnation_threshold <- median(first20_ei) * 0.01
  }
  } else {
  	if (!use_2sigma_method && !is.null(stagnation_threshold) && ei_new < stagnation_threshold) {
    		use_2sigma_method <- TRUE
  	}
  }

  
  # ----------------- Add selected point to the experimental sequence -----------------
  y_new <- test_function(x_new)
  design_seq_entropygreed_impove <- rbind(design_seq_entropygreed_impove, x_new)
  y_seq_entropygreed_impove <- c(y_seq_entropygreed_impove, y_new)
  y_min_entropygreed_impove[k+1] <- min(y_seq_entropygreed_impove)
  
  # Record the actually adopted EI value
  ei_history <- c(ei_history, ei_new)
  
  k <- k + 1
}

# --------------------------------  Return results of current iteration  -------------------------------------
  list(
  y_min_EI = y_min_EI,
  
  y_min_greed = y_min_greed,
  
  y_min_entropygreed = y_min_entropygreed,
  
  y_min_RS = y_min_RS,
  
  y_min_entropygreed_impove = y_min_entropygreed_impove,
  
  y_min_HEI = y_min_HEI
  )

}


stopCluster(cl)

# Pre-allocate result matrices
Matrix_y_min_EI <- matrix(NA_real_, nrow=m, ncol=a)

Matrix_y_min_greed <- matrix(NA_real_, nrow=m, ncol=a)

Matrix_y_min_HEI <- matrix(NA_real_, nrow=m, ncol=a)

Matrix_y_min_entropygreed <- matrix(NA_real_, nrow=m, ncol=a)

Matrix_y_min_RS <- matrix(NA_real_, nrow=m, ncol=a)

Matrix_y_min_entropygreed_impove <- matrix(NA_real_, nrow=m, ncol=a)


for (j in 1:a) {
  Matrix_y_min_EI[, j] <- results[[j]]$y_min_EI
  
  Matrix_y_min_greed[, j] <- results[[j]]$y_min_greed
  
  Matrix_y_min_HEI[, j] <- results[[j]]$y_min_HEI

  Matrix_y_min_entropygreed[, j] <- results[[j]]$y_min_entropygreed
  
  Matrix_y_min_RS[, j] <- results[[j]]$y_min_RS

  Matrix_y_min_entropygreed_impove[, j] <- results[[j]]$y_min_entropygreed_impove
}

## ----------------------------------- Visualization -------------------------------------- 

row_means_min_EI <- rowMeans(Matrix_y_min_EI)

row_means_min_greed <- rowMeans(Matrix_y_min_greed)

row_means_min_HEI <- rowMeans(Matrix_y_min_HEI, na.rm = TRUE)

row_means_min_entropygreed <- rowMeans(Matrix_y_min_entropygreed)

row_means_min_entropygreed_impove <- rowMeans(Matrix_y_min_entropygreed_impove)

row_means_min_RS <- rowMeans(Matrix_y_min_RS)





#-------------------------------  Plot BFOV -----------------------------------------
plot(x = 1:m, y = row_means_min_EI, type = "l", lwd = 2, col = "#2C3E50",
     xlab = "black-box evaluations (n)", ylab = "average BFOV", main = "average progress")
lines(x = 1:m, y = row_means_min_greed, col = "#27AE60", lwd = 2)
lines(x = 1:m, y = row_means_min_entropygreed, col = "#E74C3C", lwd = 2, lty = 4)
lines(x = 1:m, y = row_means_min_entropygreed_impove, col = "#E74C3C", lwd = 2)
lines(x = 1:m, y = row_means_min_RS, col = "#E74C3C", lwd = 2, lty = 3)
lines(x = 1:m, y = row_means_min_HEI, col = "#7EA8BE", lwd = 2, lty = 1)  

legend("topright", 
       legend = c("EGO", "Greedy-EGO", "ELG-EGO", "AELG-EGO", "RLG-EGO", "HEI-EGO"),
       col = c("#2C3E50", "#27AE60", "#E74C3C", "#E74C3C", "#E74C3C", "#7EA8BE"),
       lty = c(1, 1, 4, 1, 3, 1), lwd = 2, cex = 1, bty = "n")

#------------------------------------- Draw Boxplot -------------------------------------

dev.new()

final_EI       <- Matrix_y_min_EI[m, ]
final_greed    <- Matrix_y_min_greed[m, ]
final_entropy  <- Matrix_y_min_entropygreed[m, ]
final_AELG     <- Matrix_y_min_entropygreed_impove[m, ]
final_RS       <- Matrix_y_min_RS[m, ]
final_HEI      <- Matrix_y_min_HEI[m, ]


final_data <- data.frame(
  EGO        = final_EI,
  Greedy = final_greed,
  ELG    = final_entropy,
  AELG   = final_AELG,
  RLG    = final_RS,
  HEI    = final_HEI
)


boxplot(final_data,
        col = c("#2C3E50", "#27AE60", "#E74C3C", "#E74C3C", "#E74C3C", "#7EA8BE"),
        ylab = "Best objective value at final iteration",
        main = "Final optimization results",
        las = 1,           
        cex.axis = 1.1,
        outline = FALSE)   
