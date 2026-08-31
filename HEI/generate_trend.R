#' Description:
#'   This function generates possible polynomial basis, which can be fitted given the # of initial points.
#' The reason why we use ratio is that Loeppky et al. (2009) suggest to use 10 d initial points to fit the data.
#' @param p ratio of # of initial points vs. dimension
#' @param d the dimension of the optimization problem
#' @return all feasible complete polynomials given the # of initial points.
#' @export

trend <- function(p=10, d=dim){
  Tre = NULL;
  if (d == 1){
    k = min(4, p-2);
    temp = "y~x1";
    i = 1;
    while(i <= k){
      Tre = c(Tre,list(temp, i+1));
      temp = paste0(temp, "+I(x1^", i+1, ")");
      i = i + 1;
    }
  }
  else {
    k = 0;
    while(( p * d - 2 ) >= choose(d+k,d)) {
      k = k + 1;
    }
    k = k-1;
    if (k >=1) {
      for (j in k:1) {
        I = diag(d);
        M = matrix(rep(0,d), nrow = 1);
        t = 0;
        while(t < j) {
          t = t + 1;
          n_row = nrow(M);
          N = matrix( , nrow = n_row * d, ncol = d);
          for(l in 1:d) {
            N[(1+(l-1)*n_row):(l*n_row),] = M + I[l, ];
          }
          M = rbind(M,N);
        }
        M = unique(M);
        l =  nrow(M);

        n = 1;
        formu = NULL;
        while(n <= nrow(M)) {
          subfor = NULL;
          for (i in 1:(d-1)) {
            subfor = paste0(subfor,"x",i,"^",as.character(M[n,i]),"*");
          }
          subfor = paste0(subfor,"x",d,"^",as.character(M[n,d]));
          formu = c(formu, paste0("I(",subfor,")"));
          n = n+1;
        }
        Tre = c(Tre,list(paste("y ~ ", paste(formu[-1], collapse= "+")),l));
      }
    }
  }
  Tre = c(Tre,list("y ~ 1",1));
  return (Tre);
}

