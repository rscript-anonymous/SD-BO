#' Description:
#'  This function fit the data with kergp.
#' @param data a list of data with x and y.
#' @param cov_type a correlation function.
#' @param trend string expression, to capture the trend of the underlying function.
#' @param init a vector, the initial values for GP length parameters.
#' @param low a positive value, the lower bound for length parameters.
#' @param up a positive value, the upper bound for length parameters.
#' @return the fitted GP model.
#' @export
#'
#'
fitting <- function(data, cov_type=NULL,
                    trend=NULL, init=NULL,
                    low=NULL, up=NULL, nugget=0){

  d = ncol(data$x);

  n_cores = parallel::detectCores();
  X = data$x;
  Y = data$y;

  res <- DiceKriging::km(formula = stats::as.formula(trend),
                         design=X, response=Y, covtype=cov_type,
                         lower=low, upper=up, nugget=nugget);

  ## TO DO if the new added point fails the fitting,
  ## we need an extra step to handle this.

  return(res);
}
