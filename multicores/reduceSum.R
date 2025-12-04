# reduce Sum

# Preparation ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if(getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/'){
  setwd('multistateModel/multicores')
}
print(getwd())


library(rstan)

options(mc.cores = parallel::detectCores())  # enable threading

stan_model <- stan_model("reducesum.stan")


N <- 1000
y <- rnorm(N, 5, 2)
data_list <- list(N = N, y = y, y_index = 1:N)

t0 <- Sys.time()
fit <- sampling(stan_model("reduceSum.stan"),
                data = data_list,
                chains = 1, iter = 10,
                cores = getOption("mc.cores", 1L),)
t1 <- Sys.time()
t1 - t0