# This script compares the computational time of four Bayesian Optimization methods
# using parallel computing:
#   - EI 
#   - Greedy-EI
#   - ELG-EGO
#   - RLG-EGO
#
# Each method starts from the same space‑filling initial design (MaxEnt) and
# sequentially queries the black box 100 evaluations.  All methods use a Gaussian
# Process surrogate with a Matérn 5/2 kernel and a small nugget.  Internal
# acquisition maximisation is carried out by the GenSA global optimizer.
# 
#
# Dependencies: DiceKriging, lhs, GenSA, plgp, doParallel, foreach
# ==============================================================================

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

num_cores <- 50


# Initialize parameters
  a <- num_cores  			# Number of independent runs
  dim <- 2  				# Dimension of the input space
  lb <- rep(0, dim)
  ub <- rep(10, dim)
  Lr_max <- 0.2
# Initialize variables
  n_ini <- 10 * dim 			# Number of initial experiments
  m <- 100    				# Number of sequential experiments
  epoch <- 10 				# Number of warm restarts
  prob_fixed_greedy <- 0.1 		# Exploration probability for the fixed-greedy algorithm
  s <- 0

# Define the test function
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



#Utility functions
EI_value <- function(x, model, y_best) {
  pred <- predict(model, newdata = matrix(x, nrow = 1), type = "UK")  # Input is a matrix
  mu <- pred$mean
  sigma <- pred$sd
  imp <- y_best - mu
  return(imp * pnorm(imp / sigma) + sigma * dnorm(imp / sigma))
}

NEI_value <- function(x, model, y_best) {
  -EI_value(x, model, y_best)
}


matern5_2_kernel <- function(s1, s2, theta) {
  r <- sqrt(sum((s1 - s2)^2 / theta^2))
  sqrt5 <- sqrt(5)
  (1 + sqrt5 * r + (5 / 3) * r^2) * exp(-sqrt5 * r)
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

# Define CosineAnnealingWarmRestarts function
cosine_annealing_warm_restarts <- function(step, lr_max, lr_min, T_0, T_mult) {

  start_step <- 0
  current_T <- T_0
  cycle_index <- 0
  restart_points <- integer(0)
  
  while (start_step <= step) {
    if (step < start_step + current_T) {
      steps_in_cycle <- step - start_step
      # Cosine annealing formula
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
maxent <- function(n, dim, theta = 0.1, g = 0.01, T_iter = 50000)
{

if (length(theta) == 1) theta <- rep(theta, dim)
X <- matrix(runif(n * dim), ncol = dim)
K <- covar.sep(X, d = theta, g = g)
ldetK <- determinant(K, logarithm = TRUE)$modulus
for (t in 1:T_iter) {
row <- sample(1:n, 1)
xold <- X[row, ]
X[row, ] <- runif(dim)
Kprime <- covar.sep(X, d = theta, g = g)
ldetKprime <- determinant(Kprime, logarithm = TRUE)$modulus

if (ldetKprime > ldetK) { ldetK <- ldetKprime
} else { X[row, ] <- xold }
}

return(X)
}


cl <- makeCluster(num_cores)
registerDoParallel(cl)

clusterExport(cl, c("test_function", "EI_value", "NEI_value", "matern5_2_kernel", 
                   "K_matrix", "EN", "RS", "is_invertible", "cosine_annealing_warm_restarts",
                   "lb", "ub", "dim", "n_ini", "m", "epoch", "prob_fixed_greedy", "Lr_max", 
                   "km", "predict", "GenSA", "randomLHS", 
                   "maximinLHS", "maxent"))

clusterEvalQ(cl, {
  library(DiceKriging)
  library(lhs)
  library(GenSA)
  library(plgp)
})
# ------------------------------- Execute parallel computation -------------------------------

# Execute the parallel loop
results <- foreach(j = 1:a, .packages = c("DiceKriging", "lhs", "GenSA", "plgp"), 
                   .combine = "list", .multicombine = TRUE) %dopar% {
  
  gc()
  
  # Initialize result vectors 
  TIME_vector_EI <- numeric(m)
  
  TIME_vector_greed <- numeric(m)
  
  TIME_vector_entropygreed <- numeric(m)
  
  TIME_vector_RS <- numeric(m)
  
  # Generate initial design (maximum entropy design)
  design_ini <- maxent(n_ini, dim) * (ub - lb) + lb
  y_ini <- apply(design_ini, 1, test_function)
  




#---------------------------------- EI method ---------------------------------------
  design_seq_EI <- design_ini
  y_seq_EI <- y_ini
  k <- 0
  
  while (k < m) {
    runtime <- system.time({
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_EI, response = y_seq_EI, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skipping this iteration.\n")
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
    })
    TIME_vector_EI[k + 1] <- runtime[1]
    k <- k + 1
  }
  
#----------------------------------- Greedy method -----------------------------------
  design_seq_greed <- design_ini
  y_seq_greed <- y_ini
  k <- 0
  
  while (k < m) {
    runtime <- system.time({
      u <- prob_fixed_greedy
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_greed, response = y_seq_greed, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skipping this iteration.\n")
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
    })
    TIME_vector_greed[k + 1] <- runtime[1]
    k <- k + 1
  }

#-------------------------------- ELG method ---------------------------------------
  design_seq_entropygreed <- design_ini
  y_seq_entropygreed <- y_ini
  k <- 0
  
  while (k < m) {
    runtime <- system.time({
      u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m / epoch, 1)
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_entropygreed, response = y_seq_entropygreed, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skipping this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      
      # Select the next point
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
    })
    TIME_vector_entropygreed[k + 1] <- runtime[1]
    k <- k + 1
  }
    
# --------------------------------- RLG method ----------------------------------------
  design_seq_RS <- design_ini
  y_seq_RS <- y_ini
  k <- 0
  
  while (k < m) {
    runtime <- system.time({
      u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m / epoch, 1)
      
      GP_seq <- tryCatch({
        km(formula = ~ 1, design = design_seq_RS, response = y_seq_RS, 
           covtype = "matern5_2", nugget = 1e-6, lower= rep(0.01, dim), control = list(trace = FALSE))
      }, error = function(e) {
        cat("GP_seq model fitting failed, skipping this iteration.\n")
        return(NULL)
      })
      
      if (is.null(GP_seq)) break
      
      # Select the next point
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
    })
    TIME_vector_RS[k + 1] <- runtime[1]
    k <- k + 1
  }
  



# -------------------------------- Return results for the current iteration ---------------------------------
  # Return all results
  list(
  TIME_EI = TIME_vector_EI,
  
  TIME_greed = TIME_vector_greed,
  
  TIME_entropygreed = TIME_vector_entropygreed,
  
  TIME_RS = TIME_vector_RS
  
  )

}# End of parallel loop

# Stop the parallel backend
stopCluster(cl)

# Preallocate result matrices
Matrix_y_TIME_EI <- matrix(NA_real_, nrow = m, ncol = a)

Matrix_y_TIME_greed <- matrix(NA_real_, nrow = m, ncol = a)

Matrix_y_TIME_entropygreed <- matrix(NA_real_, nrow = m, ncol = a)

Matrix_y_TIME_RS <- matrix(NA_real_, nrow = m, ncol = a)


for (j in 1:a) {
  Matrix_y_TIME_EI[, j] <- results[[j]]$TIME_EI
  
  Matrix_y_TIME_greed[, j] <- results[[j]]$TIME_greed

  Matrix_y_TIME_entropygreed[, j] <- results[[j]]$TIME_entropygreed
  
  Matrix_y_TIME_RS[, j] <- results[[j]]$TIME_RS

}





row_means_TIME_EI <- rowMeans(Matrix_y_TIME_EI)

row_means_TIME_greed <- rowMeans(Matrix_y_TIME_greed)

row_means_TIME_entropygreed <- rowMeans(Matrix_y_TIME_entropygreed)

row_means_TIME_RS <- rowMeans(Matrix_y_TIME_RS)


cat("Average EI runtime (seconds):", sum(row_means_TIME_EI), "\n")
cat("Average Greedy runtime (seconds):", sum(row_means_TIME_greed), "\n")
cat("Average ELG runtime (seconds):", sum(row_means_TIME_entropygreed), "\n")
cat("Average RS runtime (seconds):", sum(row_means_TIME_RS), "\n")