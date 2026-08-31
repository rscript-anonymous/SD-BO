# Comparison of Design Methods: RS, EN, and Static MmLHD
# This script compares two sequential design criteria — Minimum R-squared (RS) and
# Maximum Entropy (EN) — against a static maximin Latin hypercube design (MmLHD)
# for building Gaussian process emulators of computer experiments.
# The test function is the Zhou (1998) function.
#
# Workflow:
#   1. In each simulation run:
#      a. A reference maximin LHD of size 50 is generated and a GP is fitted;
#         this same design serves as the static MmLHD baseline.
#      b. An initial maximin LHD of size 40 is created.
#      c. From the initial design, 10 points are added sequentially using the
#         RS criterion, forming a 50‑point augmented design.
#      d. Independently, from the same initial design, 10 points are added
#         sequentially using the EN criterion, forming another 50‑point design.
#      e. Prediction accuracy (EMSPE) is evaluated on a common random test set
#         for the three resulting GP models: RS‑augmented, EN‑augmented, and the
#         static MmLHD (reference GP).
#   2. Repeat for a total of 200 simulation runs.
#   3. Compare EMSPE distributions via boxplots and report average computation times.


#install.packages("DiceKriging")
library(DiceKriging)
#install.packages("lhs")
library(lhs)

gc()
# ---- Initialize accumulators and vectors ----
mse1_sum <- 0
mse2_sum <- 0
mse1_vector <- c()
mse2_vector <- c()
mse3_vector <- c()
number_simulation <- 0

c <- 200                         # Number of simulation runs
TIME_vector_RS <- matrix(NA_real_, nrow = c, ncol = 1)
TIME_vector_EN <- matrix(NA_real_, nrow = c, ncol = 1)


for (j in 1:c) {

  # ---- Simulation-specific parameters ----
  n_maximin <- 50               # Design size for the reference maximin GP model
  n_ini     <- 40               # Size of the initial design for sequential methods
  n_seq     <- 10               # Number of sequential design points to add
  dim       <- 5                # Dimension of the input space
  n_test    <- 1000             # Number of test points for EMSPE evaluation
  skip_big_loop <- FALSE        # Flag to skip current loop if GP fitting fails
  min_range <- 0
  max_range <- 1
  n_samples <- 20000            # Number of Monte Carlo samples for optimization
  bounds <- c(min_range, max_range)

#-------  Test function  ----------
test_function <- function(xx)
{
  xxa <- 10 * (xx-1/3)
  xxb <- 10 * (xx-2/3)
  norma <- sqrt(sum(xxa^2))
  normb <- sqrt(sum(xxb^2))
  
  phi1 <- (2*pi)^(-dim/2) * exp(-0.5*(norma^2))
  phi2 <- (2*pi)^(-dim/2) * exp(-0.5*(normb^2))
  
  y <- (10^dim)/2 * (phi1 + phi2)
  return(y)
}




#---- Generate maximin LHD using the lhs package ----



    n <- n_maximin  
    design1_maximinlhs <- maximinLHS(n, dim)


    design1 <- apply(design1_maximinlhs, 2, function(x) x * (max_range - min_range) + min_range)

    # Evaluate test function at the maximin design points
    y <- apply(design1, 1, test_function)  

    

    # ---- Fit reference GP model ----
    GP_maximin20 <- tryCatch({
        km(formula = ~ 1, design = design1, response = y, covtype = "gauss", control = list(trace = TRUE))
    }, error = function(e) {
        cat("GP_maximin20 model fitting failed, skipping this simulation.\n")
        skip_big_loop <<- TRUE  
        return(NULL)
    })

    if (skip_big_loop) {
        next  
    }

 
    # ---- Initial design for sequential methods ----

    n <- n_ini  
    design2_maximinlhs_ini <- maximinLHS(n, dim)

    design2_ini <- apply(design2_maximinlhs_ini, 2, function(x) x * (max_range - min_range) + min_range)
    
    y_ini <- apply(design2_ini, 1, test_function)  

    GP_seq_ini <- tryCatch({
        km(formula = ~ 1, design = design2_ini, response = y_ini, covtype = "gauss", control = list(trace = TRUE))
    }, error = function(e) {
        cat("GP_seq_ini model fitting failed, skipping this simulation.\n")
        skip_big_loop <<- TRUE
        return(NULL)
    })

    if (skip_big_loop) {
        next
    }


# ===================== RS Method =====================

    runtime <- system.time({
    designseq_RS <- design2_ini
    GP_seq_RS <- GP_seq_ini
    y_seq_RS <- y_ini

    # Sequential optimization
    for (i in 1:n_seq) {
        theta_RS <- GP_seq_RS@covariance@range.val  

        # Monte Carlo optimization for RS criterion
        monte_carlo_optimize_RS <- function(n_samples, designseq_RS, theta, bounds) {
            best_x <- NULL
            best_fval <- Inf

            for (i in 1:n_samples) {
                x_sample <- runif(dim, min = bounds[1], max = bounds[2])  
		    # Compute sum of squared exponentially decaying distances
                distance_sq <- colSums((t(designseq_RS) - x_sample)^2 / theta^2)
			fval <- sum(exp(-2 * distance_sq))
                
                if (fval < best_fval) {
                    best_fval <- fval
                    best_x <- x_sample
                }
            }

            return(list(best_x = best_x, best_fval = best_fval))
        }

        result <- monte_carlo_optimize_RS(n_samples, designseq_RS, theta_RS, bounds)

        designseq_RS <- rbind(designseq_RS, result$best_x)
        y_new_RS <- test_function(result$best_x)
        y_seq_RS <- c(y_seq_RS, y_new_RS)

        GP_seq_RS <- tryCatch({
            km(formula = ~ 1, design = designseq_RS, response = y_seq_RS, covtype = "gauss", control = list(trace = TRUE))
        }, error = function(e) {
            cat("GP_seq_RS model fitting failed, skipping this simulation.\n")
            skip_big_loop <<- TRUE
            return(NULL)
        })

        if (skip_big_loop) {
            break
        }
    }
	
  	if (skip_big_loop) {
    	next  
  	}
    })
    TIME_vector_RS[j] <- runtime[1]



# ===================== EN Method =====================
    runtime <- system.time({
    designseq_EN <- design2_ini
    GP_seq_EN <- GP_seq_ini
    y_seq_EN <- y_ini


    # Gaussian kernel function
	gaussian_kernel <- function(s1, s2, theta) {
		sum_sq <- sum((s1 - s2)^2 / theta^2)  
		return(exp(-sum_sq))  
	}

    for (i in 1:n_seq) {
  	n <- nrow(designseq_EN)
  	K <- matrix(0, n, n)
	theta_EN <- GP_seq_EN@covariance@range.val
  	for (p in 1:n) {
    		for (q in 1:n) {
      		K[p, q] <- gaussian_kernel(designseq_EN[p, ], designseq_EN[q, ], theta_EN)
    		}
  	}

  	#Monte Carlo optimization for EN criterion
    	monte_carlo_optimize_EN <- function(n_samples, designseq_EN, theta_EN, bounds) {
            best_x <- NULL
            best_fval <- Inf
            for (i in 1:n_samples) {
                x_sample <- runif(dim, min = bounds[1], max = bounds[2])  
                k_vector <- c()
                for (p in 1:n) {
                  k_vector[p] <- gaussian_kernel(x_sample, designseq_EN[p, ], theta_EN)
                }
                fval <- t(k_vector)%*%solve(K)%*%k_vector
                	if (fval < best_fval) {
                    	best_fval <- fval
                    	best_x <- x_sample
                	}
             }
		return(list(best_x = best_x, best_fval = best_fval))
	}

	result_EN <- monte_carlo_optimize_EN(n_samples, designseq_EN, theta_EN, bounds)
        
	designseq_EN <- rbind(designseq_EN, result_EN$best_x)
        y_new_EN <- test_function(result_EN$best_x)  
        y_seq_EN <- c(y_seq_EN, y_new_EN)

        GP_seq_EN <- tryCatch({
            km(formula = ~ 1, design = designseq_EN, response = y_seq_EN, covtype = "gauss", control = list(trace = TRUE))
        }, error = function(e) {
            cat("GP_seq_EN model fitting failed, skipping this simulation.\n")
            skip_big_loop <<- TRUE
            return(NULL)
        })

        if (skip_big_loop) {
            break
        }

	}
    })
    TIME_vector_EN[j] <- runtime[1]

    # ---- Test set generation and MSE computation ----
    design_test <- randomLHS(n_test, dim)
    design_test <- apply(design_test, 2, function(x) x * (max_range - min_range) + min_range)
    y_test <- apply(design_test, 1, test_function)

    # Predict with reference GP
    pred_maximin20 <- predict(GP_maximin20, newdata = design_test, type = "SK")
    y_pred_maximin20 <- pred_maximin20$mean
    mse1 <- mean((y_test - y_pred_maximin20)^2)

    # Predict with RS sequential GP
    pred_seq_RS <- predict(GP_seq_RS, newdata = design_test, type = "SK")
    y_pred_seq_RS <- pred_seq_RS$mean
    mse2 <- mean((y_test - y_pred_seq_RS)^2)

    # Predict with EN sequential GP
    pred_seq_EN <- predict(GP_seq_EN, newdata = design_test, type = "SK")
    y_pred_seq_EN <- pred_seq_EN$mean
    mse3 <- mean((y_test - y_pred_seq_EN)^2)

    # Store results
    mse1_vector <- c(mse1_vector, mse1)
    mse2_vector <- c(mse2_vector, mse2)
    mse3_vector <- c(mse3_vector, mse3)
    number_simulation <- number_simulation + 1

    # Clean workspace for next simulation run (keep accumulators and vectors)
    rm(list = setdiff(ls(), c("mse1_sum", "mse2_sum", "mse1_vector", "mse2_vector", "mse3_vector", "TIME_vector_RS", "TIME_vector_EN", "j", "number_simulation")))
}

# ---- Average computation times ----
cat("Average time for RS:", mean(TIME_vector_RS, na.rm = TRUE), "seconds\n")
cat("Average time for EN:", mean(TIME_vector_EN, na.rm = TRUE), "seconds\n")


# ==================== EMSPE Boxplots ====================

boxplot(mse2_vector, mse3_vector, mse1_vector, names = c("GP_seq_R-squared", "GP_seq_Entropy", "GP_MmLHD"), main = "Design Method Performance in 50 Trials", col = c("lightblue", "lightgreen", "lightcoral"),outline = FALSE)





