# Try openmp here

# Preparation ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if(getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/'){
  setwd('multistateModel/multicores')
}
print(getwd())



# Library ----
library(cowplot)
library(expm)
library(magrittr)
library(tidyverse)
library(tidyr)
library(dplyr)
library(msm)
library(rstan)
library(Rcpp)




# Loading Rcpp
sourceCpp('openmp.cpp')




# x <- (1:10^9)/10000
# t0 <- Sys.time()
# a <- parallel_square(x, 8)
# t1 <- Sys.time()
# t1 - t0
t0 <- Sys.time()
f <- expmat_test(10000000, 1)
t1 <- Sys.time()
t1 - t0

t0 <- Sys.time()
f <- expmat_test(10000000, 2)
t1 <- Sys.time()
t1 - t0

t0 <- Sys.time()
f <- expmat_test(10000000, 4)
t1 <- Sys.time()
t1 - t0

t0 <- Sys.time()
f <- expmat_test(10000000, 8)
t1 <- Sys.time()
t1 - t0



t0 <- Sys.time()
expmat_taylor_parallel(10000000, 1, 6)
t1 <- Sys.time()
t1 - t0






A <- matrix(c(-0.18, 0.03, 0.04, 0.05, 0.06,
              0.03, -0.18, 0.04, 0.05, 0.06,
              0.03, 0.04, -0.18, 0.05, 0.06,
              0.03, 0.04, 0.05, -0.18, 0.06,
              0.03, 0.04, 0.05, 0.06, -0.18), 5, 5, byrow=TRUE)

# Infinity norm (max row sum)
norm_inf <- norm(A, type = "I")    # same as ∞-norm
# 1-norm (max column sum)
norm_1 <- norm(A, type = "1")
# Frobenius
norm_F <- norm(A, type = "F")

norm_inf
norm_1
norm_F