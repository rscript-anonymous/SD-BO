#' Description:
#'    This function selects the model based on the initial data with BIC criterion.
#' @param data matrix, observed data
#' @param tres a list of the available trends
#' @param cov_type the type of correlation function, by default, it is set as "matern5_2".
#' @return the selected basis functions and the selected best model
#' @export

modelSelection <- function(data, tres, cov_type) {

  ## extract the data.
  y = data$y;
  X = data$x;

  ## get the length of the trends.
  n_models = length(tres) / 2;
  idx = n_models;

  ## store the current best value, model and trend.
  current_best = Inf;
  best_model = NULL;
  best_tre = NULL;

  ## get the number of cores
  n_cores = parallel::detectCores();
  while (idx > 0) {

    ## fit the model.
    model <- DiceKriging::km(formula = stats::as.formula(tres[[2*idx - 1]]),
                           design=X, response=y, covtype=cov_type,
                           multistart = n_cores)

    ## Use BIC to get the best trend.
    BIC = -model@logLik + tres[[2*idx]] * log(model@n);
    if (BIC < current_best) {
      current_best = BIC;
      best_model = model;
      best_tre = tres[[2*idx-1]];
    }
    idx = idx - 1;
  }

  return (list(model=best_model, tre=best_tre))
}
