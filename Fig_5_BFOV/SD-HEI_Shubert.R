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



n_grid <- 100
dim <- 2
lb <- rep(-10, dim)
ub <- rep(10, dim)
Lr_max <- 0.2
n_ini <- 10 * dim
m <- 100
epoch <- 10
prob_fixed_greedy <- 0.1
beta <- 0.01
a <- num_cores


test_function <- function(xx){ 
  x1 <- xx[1]
  x2 <- xx[2]
  ii <- c(1:5)
	
  sum1 <- sum(ii * cos((ii+1)*x1+ii))
  sum2 <- sum(ii * cos((ii+1)*x2+ii))
	
  y <- sum1 * sum2
  return(y)
}

# Utility functions
EI_value <- function(x, model, y_best) {
  pred <- predict(model, newdata = matrix(x, nrow = 1), type = "UK")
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
  (1 + sqrt(5) * r + (5 / 3) * r^2) * exp(-sqrt(5) * r)
}

EN <- function(x_sample, design_seq, K, theta) {
  k_vec <- k_vector(x_sample, design_seq, theta)
  crossprod(k_vec, solve(K) %*% k_vec)
}

RS <- function(x_sample, design_seq, theta) {
  diff <- sweep(design_seq, 2, x_sample, "-") / theta
  r <- sqrt(rowSums(diff^2))
  k_vals <- (1 + sqrt(5) * r + (5 / 3) * r^2) * exp(-sqrt(5) * r)
  sum(k_vals^2)
}

is_invertible <- function(mat, tol = 1e-6) {
  abs(det(mat)) >= tol
}

LCB_value <- function(x, model, kappa = qnorm(0.99)) {
  pred <- predict(model, newdata = matrix(x, nrow = 1), type = "UK")
  pred$mean - kappa * pred$sd
}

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

maxent <- function(n, dim, theta = 0.1, g = 0.01, T_iter = 50000) {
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
    if (ldetKprime > ldetK) {
      ldetK <- ldetKprime
    } else {
      X[row, ] <- xold
    }
  }
  return(X)
}


cl <- makeCluster(num_cores)
registerDoParallel(cl)

clusterExport(cl, c("HEI_path", "test_function", "EI_value", "NEI_value", 
                   "matern5_2_kernel", "K_matrix", "EN", "RS", "is_invertible", 
                   "LCB_value", "cosine_annealing_warm_restarts",
                   "lb", "ub", "dim", "n_ini", "m", "epoch", "prob_fixed_greedy", 
                   "beta", "Lr_max", "km", "predict", "GenSA", "randomLHS", 
                   "maximinLHS", "maxent", "BO", "easyHEI")) 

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

# ------------------------- Execute parallel computation -------------------------
results <- foreach(j = 1:a, .packages = c("DiceKriging", "lhs", "GenSA", "plgp"), 
                   .combine = "list", .multicombine = TRUE) %dopar% {
  
  gc()
  

  y_min_HEI_greed   <- numeric(m)   
  y_min_HEI_ELG     <- numeric(m)   
  y_min_HEI_RLG     <- numeric(m)   
  y_min_HEI         <- numeric(m)   
  

  design_ini <- maxent(n_ini, dim) * (ub - lb) + lb
  colnames(design_ini) <- sprintf("x%s", 1:dim)
  y_ini <- apply(design_ini, 1, test_function)
  
  base_seed <- 2026
  task_seed <- base_seed + j * 1000
  
  # -------------------- HEI --------------------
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
  y_min_HEI <- cum_best_all[(n_ini + 1):(n_ini + m)]
  
  # -------------------- Greedy-HEI --------------------
  set.seed(task_seed)
  design_seq_greed <- design_ini
  y_seq_greed <- y_ini
  k <- 0
  while (k < m) {
    u <- prob_fixed_greedy
    
    GP_seq <- tryCatch({
      km(formula = ~1, design = design_seq_greed, response = y_seq_greed,
         covtype = "matern5_2", nugget = 1e-6, lower = rep(0.01, dim), control = list(trace = FALSE))
    }, error = function(e) {
      cat("GP_seq model fitting failed, skip this iteration.\n")
      return(NULL)
    })
    if (is.null(GP_seq)) break
    
    prob <- runif(1, 0, 1)
    if (prob < u) {

      x_new <- runif(dim, min = lb, max = ub)
    } else {

      x_new <- BO(method = "HEI_WEAK", model = GP_seq, low = lb, up = ub)
    }
    y_new <- test_function(x_new)
    
    design_seq_greed <- rbind(design_seq_greed, x_new)
    y_seq_greed <- c(y_seq_greed, y_new)
    y_min_HEI_greed[k + 1] <- min(y_seq_greed)
    k <- k + 1
  }
  
  # -------------------- EN-HEI --------------------
  set.seed(task_seed)
  design_seq_entropygreed <- design_ini
  y_seq_entropygreed <- y_ini
  k <- 0
  while (k < m) {
    u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m / epoch, 1)
    
    GP_seq <- tryCatch({
      km(formula = ~1, design = design_seq_entropygreed, response = y_seq_entropygreed,
         covtype = "matern5_2", nugget = 1e-6, lower = rep(0.01, dim), control = list(trace = FALSE))
    }, error = function(e) {
      cat("GP_seq model fitting failed, skip this iteration.\n")
      return(NULL)
    })
    if (is.null(GP_seq)) break
    
    prob <- runif(1, 0, 1)
    theta_seq <- GP_seq@covariance@range.val
    
    if (prob < u) {

      K <- K_matrix(design_seq_entropygreed, theta_seq)
      if (!is_invertible(K)) diag(K) <- diag(K) + 1e-6
      out <- GenSA(
        lower = lb, upper = ub,
        fn = function(x) EN(x, design_seq_entropygreed, K, theta_seq),
        control = list(maxit = 5000, nb.stop.improvement = 500)
      )
      x_new <- out$par
    } else {

      x_new <- BO(method = "HEI_WEAK", model = GP_seq, low = lb, up = ub)
    }
    
    y_new <- test_function(x_new)
    design_seq_entropygreed <- rbind(design_seq_entropygreed, x_new)
    y_seq_entropygreed <- c(y_seq_entropygreed, y_new)
    y_min_HEI_ELG[k + 1] <- min(y_seq_entropygreed)
    k <- k + 1
  }
  
  # -------------------- RS-HEI --------------------
  set.seed(task_seed)
  design_seq_RS <- design_ini
  y_seq_RS <- y_ini
  k <- 0
  while (k < m) {
    u <- cosine_annealing_warm_restarts(k, Lr_max, 0, m / epoch, 1)
    
    GP_seq <- tryCatch({
      km(formula = ~1, design = design_seq_RS, response = y_seq_RS,
         covtype = "matern5_2", nugget = 1e-6, lower = rep(0.01, dim), control = list(trace = FALSE))
    }, error = function(e) {
      cat("GP_seq model fitting failed, skip this iteration.\n")
      return(NULL)
    })
    if (is.null(GP_seq)) break
    
    prob <- runif(1, 0, 1)
    theta_seq <- GP_seq@covariance@range.val
    
    if (prob < u) {

      out <- GenSA(
        lower = lb, upper = ub,
        fn = function(x) RS(x, design_seq_RS, theta_seq),
        control = list(maxit = 5000, nb.stop.improvement = 500)
      )
      x_new <- out$par
    } else {

      x_new <- BO(method = "HEI_WEAK", model = GP_seq, low = lb, up = ub)
    }
    
    y_new <- test_function(x_new)
    design_seq_RS <- rbind(design_seq_RS, x_new)
    y_seq_RS <- c(y_seq_RS, y_new)
    y_min_HEI_RLG[k + 1] <- min(y_seq_RS)
    k <- k + 1
  }
  
  # -------------------- Return results of current iteration --------------------
  list(
    y_min_HEI_greed = y_min_HEI_greed,
    y_min_HEI_ELG   = y_min_HEI_ELG,
    y_min_HEI_RLG   = y_min_HEI_RLG,
    y_min_HEI       = y_min_HEI
  )
}

stopCluster(cl)

# Pre-allocate result matrices

Matrix_y_min_HEI_greed <- matrix(NA_real_, nrow = m, ncol = a)
Matrix_y_min_HEI_ELG   <- matrix(NA_real_, nrow = m, ncol = a)
Matrix_y_min_HEI_RLG   <- matrix(NA_real_, nrow = m, ncol = a)
Matrix_y_min_HEI       <- matrix(NA_real_, nrow = m, ncol = a)

for (j in 1:a) {
  Matrix_y_min_HEI_greed[, j] <- results[[j]]$y_min_HEI_greed
  Matrix_y_min_HEI_ELG[, j]   <- results[[j]]$y_min_HEI_ELG
  Matrix_y_min_HEI_RLG[, j]   <- results[[j]]$y_min_HEI_RLG
  Matrix_y_min_HEI[, j]       <- results[[j]]$y_min_HEI
}


## -----------------------------------  Plot BFOV -------------------------------------- 

row_means_greed <- rowMeans(Matrix_y_min_HEI_greed)
row_means_ELG   <- rowMeans(Matrix_y_min_HEI_ELG)
row_means_RLG   <- rowMeans(Matrix_y_min_HEI_RLG)
row_means_HEI   <- rowMeans(Matrix_y_min_HEI, na.rm = TRUE)

plot(x = 1:m, y = row_means_greed, type = "l", lwd = 2, col = "#27AE60",
     xlab = "black-box evaluations (n)", ylab = "average BFOV", 
     main = "Average progress", ylim = range(c(row_means_greed, row_means_ELG, row_means_RLG, row_means_HEI)))
lines(x = 1:m, y = row_means_ELG, col = "#E74C3C", lwd = 2, lty = 4)
lines(x = 1:m, y = row_means_RLG, col = "#E74C3C", lwd = 2, lty = 3)
lines(x = 1:m, y = row_means_HEI, col = "#2C3E50", lwd = 2, lty = 1)

legend("topright", 
       legend = c("HEI", "Greedy-HEI", "EN-HEI", "RS-HEI"),
       col = c("#2C3E50", "#27AE60", "#E74C3C", "#E74C3C"),
       lty = c(1, 4, 3, 1), lwd = 2, cex = 1, bty = "n")




## -----------------------------------Draw Boxplot-------------------------------------- 
dev.new()
final_HEI   <- Matrix_y_min_HEI[m, ]
final_greed <- Matrix_y_min_HEI_greed[m, ]
final_ELG   <- Matrix_y_min_HEI_ELG[m, ]
final_RLG   <- Matrix_y_min_HEI_RLG[m, ]


final_data <- data.frame(
  HEI    = final_HEI,
  Greedy = final_greed,
  EN-HEI    = final_ELG,
  RS-HEI    = final_RLG
  
)

boxplot(final_data,
        col = c("#2C3E50","#27AE60", "#E74C3C", "#E74C3C"),
        ylab = "Best objective value at final iteration",
        main = "Final optimization results",
        las = 1, cex.axis = 1.1, outline = FALSE)