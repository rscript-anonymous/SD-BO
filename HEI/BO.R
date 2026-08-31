#' Description:
#'   This function applies the one BO step.
#' @param method string, one of the BO methods: HEI_WEAK, HEI_MMAP, HEI_DSD.
#' @param model the fitted gp model
#' @param low vector, the lower bounds for the search in each dimension.
#' @param up vector, the upper bound for the search in each dimension.
#' @param N_sample integer, the number of random evaluation.
#' @param N_restart integer, the number of optimization with random start points.
#' @param a positive value, the shape for the HEI method.
#' @param b positive value, the rate for the HEI method.
#' @return the point selected by the BO method
#' @export
#'

BO <- function(method = "HEI_DSD", model = NULL,
               low = NULL, up = NULL,
               N_sample = NULL, N_restart = NULL,   # 可保留但不再使用
               a = NULL, b = NULL,
               genSA_control = list(maxit = 5000, nb.stop.improvement = 500)) {  # 新增控制参数

  d = model@d
  q = model@p
  n = model@n

  if (is.null(up) || is.null(low)) {
    stop("ERROR: bounds not specified")
  }

  # ---------- 定义采集函数（与原代码相同）----------
  if (method == 'HEI_WEAK') {
    if (is.null(a)) a = 0.1
    if (is.null(b)) b = 0.1

    hei_weak = function(para) {
      para = matrix(para, ncol = d)
      colnames(para) <- sprintf("x%s", 1:d)
      pRVec = stats::predict(model, newdata = para, type = "UK")
      mean = pRVec$mean
      std = sqrt((model@covariance@sd2 * n + 2 * b) / (model@covariance@sd2 * (2 * a + n - q))) * pRVec$sd
      ymin = min(model@y)
      z = (ymin - mean) / std
      f = -(z * stats::pt(z, 2 * a + n - q) * std +
            sqrt((2 * a + n - q) / (2 * a + n - 2 - q)) * std *
            stats::dt(z / sqrt((2 * a + n - q) / (n - 2 - q + 2 * a)), n - 2 - q + 2 * a))
      return(f)
    }
    acquisition = hei_weak
  } else if (method == 'HEI_MMAP') { 

    ## get the covariance matrix.
    K = DiceKriging::covMatrix(model@covariance,model@X)$C;

    ## use the MMAP to get the hyperprior.
    w = t(model@y) %*% solve(K,model@y) - t(model@trend.coef) %*% t(model@F) %*% solve(K, model@F) %*% model@trend.coef;
    autotune <- function(x) {
      a = x[1];
      b = x[2];
      term1 <- a * log(b) + lgamma(a + (n - q) / 2);
      term2 <- lgamma(a) + (a + (n-q)/2 ) * log(b + w/2);
      term3 <- 0;
      term4 <- (2-1) * log(a) - 2 * a;
      return (-term1+term2-term3-term4);
    }

    par = c(1,1);
    hyper.opt = stats::optim(par, autotune);
    hyper = hyper.opt$par;
    a = hyper[1];
    b = hyper[2];

    ## definition of HEI_MMAP
    hei_mmap = function(para) {
      para = as.matrix(para, ncol = d);
      dim(para) = c(1, d);
      colnames(para) <- sprintf("x%s",seq(1:d));
      pRVec = stats::predict(model, newdata = para, type = "UK");
      mean = pRVec$mean;
      std = sqrt((model@covariance@sd2 * n + 2 * b) / (model@covariance@sd2 * (2 * a + n - q))) * pRVec$sd;
      ymin = min(model@y);
      if (std / sqrt(model@covariance@sd2) < 1e-6) {return(0);}
      else {z = (ymin - mean) / std};
      f = -(z * stats::pt(z, 2 * a + n - q) * std + sqrt((2 * a + n - q) / (2 * a + n - 2 - q)) * std * stats::dt(z / sqrt((2 * a + n - q) / ( n - 2 - q + 2 * a)), n - 2 - q + 2 * a));
      return (f);
    }
    acquisition = hei_mmap;


  } else if (method == 'HEI_DSD') {

    ## set the rate parameter
    b = b * n;

    ## definition of hei_dsd
    hei_dsd = function(para) {
      para = as.matrix(para,ncol = d);
      dim(para) = c(1,d);
      colnames(para) <- sprintf("x%s",seq(1:d));
      pRVec = stats::predict(model, newdata = para, type = "UK");
      mean = pRVec$mean;
      std = sqrt((model@covariance@sd2 * n + 2 * b) / (model@covariance@sd2 * (2 * a + n - q))) * pRVec$sd;
      ymin = min(model@y);
      if(std == 0) {return (0);}
      #if (std / sqrt(model@covariance@sd2) < 1e-6) {return(0);}
      else {z = (ymin - mean) / std};
      f = -(z * stats::pt(z, 2 * a + n - q) * std + sqrt((2 * a + n - q) / (2 * a + n - 2 - q)) * std * stats::dt(z / sqrt((2 * a + n - q) / ( n - 2 - q + 2 * a)), n - 2 - q + 2 * a));
      return (f);
    }

    acquisition = hei_dsd;

  }

  ## optimization with random initial starts
  result <- GenSA::GenSA(
    lower = low,
    upper = up,
    fn = acquisition,
    control = genSA_control
  )

  return(result$par)
}
