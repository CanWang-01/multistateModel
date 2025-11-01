# Initiation ----
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
setwd('multistateModel/parallel')
rm(list = ls())
set.seed(123)
start <- Sys.time()

library(magrittr)
library(numDeriv)
library(parallel)
library(readr)
library(rstan)
library(tidyverse)



# 1. Compile and expose Stan functions ----
n_cores <- min(2, detectCores())
print(n_cores)
cl <- makeCluster(n_cores)
print(getwd())

stan_code <- read_file('stan.txt')

clusterExport(cl, 'stan_code')
clusterEvalQ(cl, {
  library(rstan)
  sm <- stan_model(model_code = stan_code)
  rstan::expose_stan_functions(sm)
})
print('compiled')
# save.image('demonstration/faster/myenvironment.RData')
# load('demonstration/faster/myenvironment.RData')
sessionInfo()




# 2. Data preparation ----
cohort <- read.csv('dataMil/cohortInit.csv')
history <- read.csv('dataMil/history.csv')

cohort %<>% dplyr::select(-state0)
history %<>% filter(!is.na(id)) %>% 
  left_join(cohort, by = 'id') %>%
  mutate(age0 = age + time0/365,
         age1 = age + time1/365,
         stateE = ifelse(time1 > 365*5, state0, state1),
         timeE = pmin(time1, 365*5),
         time0 = floor(time0),
         timeE = floor(timeE)) %>%
  filter(time0 < 365*5)

followRS <- history %>% 
  mutate(timeE = timeE + 0.5,
         dur = timeE - time0,
         timeE2 = time0 + pmin(dur, 1825)) %>% 
  filter(id < 12000)


N <- nrow(followRS)
P <- 2
X <- as.matrix(followRS[,c('sex', 'age0')])
# t0 <- followRS$time0
# t1 <- followRS$timeE2
t <- followRS$timeE2 - followRS$time0
s0 <- followRS$state0
s1 <- followRS$stateE
# inten <- rep(0.001, N)

df_fl <- list(N = N, P = P, X = X, t = t, s0 = s0, s1 = s1)


check1 <- Sys.time()
# HMC ----
#### Function ####
logpost <- function(q){
  theta <- t(replicate(N, exp(q)))
  chunk_ids <- cut(seq_len(N), n_cores, labels=FALSE)
  chunks <- lapply(1:n_cores, function(i) list(
    s0 = s0[chunk_ids==i],
    s1 = s1[chunk_ids==i],
    t  = t[chunk_ids==i],
    
    a12 = theta[chunk_ids==i, 1],
    a13 = theta[chunk_ids==i, 2],
    a15 = theta[chunk_ids==i, 3],
    a21 = theta[chunk_ids==i, 4],
    a24 = theta[chunk_ids==i, 5],
    a25 = theta[chunk_ids==i, 6],
    a31 = theta[chunk_ids==i, 7],
    a34 = theta[chunk_ids==i, 8],
    a35 = theta[chunk_ids==i, 9],
    a42 = theta[chunk_ids==i, 10],
    a43 = theta[chunk_ids==i, 11],
    a45 = theta[chunk_ids==i, 12]))
  
  loglik <- parLapply(cl, chunks, function(ch){
    loglik <- msm_loglik(ch$s0, ch$s1, ch$t,
                         ch$a12, ch$a13, ch$a15,
                         ch$a21, ch$a24, ch$a25,
                         ch$a31, ch$a34, ch$a35,
                         ch$a42, ch$a43, ch$a45)
    return(loglik)})
  loglik_sum <- sum(unlist(loglik))
  logprior <- sum(dnorm(q, mean = -10, sd = 10, log = TRUE))
  
  logpost_val <- loglik_sum + logprior
  return(logpost_val)
}

grad_logpost <- function(q){
  gradient <- grad(logpost, q)
  return(gradient)
}



check2 <- Sys.time()
#### Set up ####
n_iter <- 20
n_par <- 12
step_size <- 0.01
n_leapfrog <- 10

chain <- matrix(NA, nrow=n_iter, ncol=n_par)
loglik_chain <- numeric(n_iter)

#### Execution ####
current_logpara <- rep(-10, n_par)
current_logpost <- logpost(current_logpara)

for (i in 1:n_iter){
  print(paste0('Interation ', i, ' : ', Sys.time()))
  # Current Hamilton
  current_p <- rnorm(n_par, 0, 1)
  
  current_U <- -current_logpost
  current_K <- sum(current_p^2) / 2
  current_H <- current_U + current_K
  
  # Leapfrog
  proposed_logpara <- current_logpara
  proposed_p <- current_p
  proposed_p <- proposed_p + 0.5 * step_size * grad_logpost(current_logpara)
  print(proposed_p)
  
  for (lf in 1:n_leapfrog) {
    proposed_logpara <- proposed_logpara + step_size * proposed_p
    if (lf != n_leapfrog) {
      proposed_p <- proposed_p + step_size * grad_logpost(proposed_logpara)
    }
  }
  
  proposed_p <- proposed_p + 0.5 * step_size * grad_logpost(proposed_logpara)
  proposed_p <- -proposed_p   # negate momentum for reversibility
  
  # 4. Proposed Hamiltonian
  proposed_logpost <- logpost(proposed_logpara)
  proposed_U <- -proposed_logpost
  proposed_K <- sum(proposed_p^2) / 2
  proposed_H <- proposed_U + proposed_K
  
  if (runif(1) < exp(current_H - proposed_H)) {
    current_logpara <- proposed_logpara
    current_logpost <- proposed_logpost
  }
  
  chain[i, ] <- current_logpara
  loglik_chain[i] <- current_logpost
  
  if (i %% 5 == 0) {
    cat("Iter", i, "logpost =", current_logpost, "\n")
  }
}
stopCluster(cl)
end <- Sys.time()

print(start)
print(check1)
print(check2)
print(end)

q()
