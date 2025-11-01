setwd('multistateModel/parallel/multilevel')
library(rstan)

rstan_options(auto_write = TRUE)
rstan_options(threads_per_chain = 10)
options(mc.cores = 4)  # 4 chains

# Fake data
N <- 100000
K <- 3
X <- matrix(rnorm(N*K), N, K)
beta_true <- c(0.5, -1, 0.8)
y <- rbinom(N, 1, plogis(X %*% beta_true))

# Compile & sample
fit <- stan_model("logistic_parallel_fixed.stan")

fit <- sampling(fit, data=list(N=N, K=K, X=X, y=y),
                chains=4, iter=1000, threads_per_chain=10)
