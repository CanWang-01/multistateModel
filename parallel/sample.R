rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if(getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan'){
  setwd('multistateModel/parallel')
}



library(Rcpp)
library(RhpcBLASctl)


blas_set_num_threads(1)
omp_set_num_threads(10) 




sourceCpp('sample.cpp')



seq <- rnorm(n = 3*10^7, mean = 10000, sd = 1)/10000


print('One core')
t0 <- Sys.time()
sumloglik_taylor(seq, n_threads = 1)
t1 <- Sys.time()
t1 - t0


print('Ten core')
t0 <- Sys.time()
sumloglik_taylor(seq, n_threads = 10)
t1 <- Sys.time()
t1 - t0






