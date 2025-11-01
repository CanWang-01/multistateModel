library(Rcpp)
library(RcppArmadillo)
Sys.setenv("PKG_CXXFLAGS"="-fopenmp")
Sys.setenv("PKG_LIBS"="-fopenmp")

setwd('multistateModel/parallel/multilevel')

Rcpp::sourceCpp("citeCpp.cpp")


set.seed(1)
N <- 1e8   # 1 million observations
K <- 3
X <- matrix(rnorm(N*K), N, K)
beta_true <- c(0.5, -1.0, 0.8)
y <- rbinom(N, 1, plogis(X %*% beta_true))
beta <- rep(0, K)



system.time({
  res1 <- parallel_loglik_grad(X, y, beta, n_threads = 1)
})
system.time({
  res10 <- parallel_loglik_grad(X, y, beta, n_threads = 10)
})
