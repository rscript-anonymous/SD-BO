#' Description:
#'   This function applies Bayesian optimization.
#' @param method string, one of the BO methods: EI, HEI_WEAK, HEI_MMAP, HEI_DSD.
#' @param r integer, a ratio of the initial points vs. dimension.
#' @param d integer, the dimension of the problem.
#' @param data a list of data including features and response.
#' @param low vector, the lower bounds for the search in each dimension.
#' @param up vector, the upper bound for the search in each dimension.
#' @param tot integer, the total number of evaluation.
#' @param f evaluation, for real case, you may want to simply add the evaluation.
#' @param model_select boolean, the indicator of applying model selection. (**recommend for some prior knowledge to restrict the search space.**).
#' @param tre prespecified trend, if NULL use either model_selection or y~1. (**recommend for some prior knowledge**).
#' @param nugget nugget parameter if there is noise in the observation, default as 0.
#' @param cov_type the choice of correlation function.
#' @param lower vector, lower bounds for GP length-scale parameters (passed to km).
#' @return The selected data and final model.
#' @export
#' @examples
#' Example for DSD
#' rm(list=ls());
#' set.seed(6);
#' r = 2;
#' d = 2;
#' low = rep(0, d);
#' up = rep(1, d);
#' tot = 60;
#' f <- DiceKriging::branin;
#' res <- easyHEI(method="HEI_DSD", r, d, low, up, tot, f, data=NULL,
#'                 model_select=FALSE, tre=NULL, nugget=0)
#' cat(min(res$data$y))


easyHEI <- function(method, r, d, data,
                    low, up, tot, f,
                    model_select=FALSE,
                    tre=NULL, nugget=0, cov_type=NULL, lower = NULL) {

  ## hide the warnings in the process
  defaultW <- getOption("warn");
  options(warn=-1);

  n_init = r * d;

  ## generate initial data points
  if ( is.null(data) ) {
    x <- low + SLHD::maximinSLHD(1, n_init, d)$Design / n_init * ( up - low );
    y = matrix(apply(x,1,f), ncol=1);
    colnames(x) <- sprintf("x%s",seq(1:d));
    data = list(x=x,y=y);
  }

  ## setup the cov_function if not specified
  if ( is.null(cov_type) ) {
    cov_type="matern5_2";
    cat("Correlation function is set by default as matern5_2!\n");
  }

  if ( !cov_type %in% c( "gauss", "matern5_2", "matern3_2", "exp", "powexp" ) ) {
    cat("ERROR! Wrong cov_type.");
    return ();
  }

  ## initialize some variables
  shape = NULL;
  rate = NULL;

  ## determine the trend by either pre-define or model selection,
  ## if not, then by default it is y~1.
  if ( model_select ){
    tres <- trend(r, d);
    pair = modelSelection(data, tres, cov_type = cov_type);
    res = pair$model;
    tre = pair$tre;
  } else if ( is.null(tre) ) {
    tre = 'y~1';
    res = NULL;
  } else {
    res = NULL;
  }

  ## count the BO steps.
  n_iter = 0;
  cat("The formula is : ", tre, '.\n');

  while( (n_iter + n_init) < tot) {

    n_iter = n_iter + 1;

    ## fit the model.
    res = fitting(data, cov_type=cov_type, trend = tre, init=init, nugget=nugget, low = lower);
    cat("==================================================\n")
    cat("length parameters : ", res@covariance@range.val, ". variance : ", res@covariance@sd2, "\n");

    ## if we use HEI_DSD, get the ratio for the prior
    if (method == "HEI_DSD" && n_iter == 1 ) {
      K = DiceKriging::covMatrix(res@covariance,res@X)$C;
      w = t(res@y) %*% solve(K, res@y) - t(res@trend.coef) %*% t(res@F) %*% solve(K, res@F) %*% res@trend.coef;
      q = res@p;
      n = res@n;

      ## Use MMAP to determine the ratio for the prior
      autotune <- function(x) {
        a = x[1];
        b = x[2];
        term1 <- a * log(b) + lgamma(a + ( n - q ) / 2);
        term2 <- lgamma(a) + (a + ( n - q ) / 2 ) * log( b + w / 2);
        term3 <- 0;
        term4 <- log(a) - 2 * a;
        return(-term1+term2-term3-term4)
      }

      par = c(1,1);
      hyper.opt = stats::optim(par, autotune);
      hyper = hyper.opt$par;
      shape = hyper[1];
      rate = hyper[2] / ( n - q );
    }

    ## BO step
    new_x <- BO(method=method, model=res,
                low=low, up=up, a=shape, b=rate);

    ## evaluate the data again.
    new_x = matrix(new_x, ncol=d);

    ## aggregate the previous observations with the new observation.
    data$x = rbind(data$x, new_x);
    data$y = rbind(data$y, f(new_x));
    cat("new selected point : ", new_x, ", with value : ", f(new_x), '.\n');
  }

  options(warn=defaultW)
  return(list(data=data, model=res))
}


