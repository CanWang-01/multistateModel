# Objective: Simulate 5-state health data with informative visit intensities 
# and estimate parameters using Bayesian MCMC (Stan).

# Preparation ----
rm(list = ls())

library(cmdstanr)
library(expm)
library(magrittr)
library(parallel)
library(posterior)
library(stringr)
library(tidyverse)



# Environment ----
# Set own working directory
env <- ifelse(str_detect(getwd(), '/home/user/nus'), 1,
              ifelse(str_detect(getwd(), 'aic|AMR'), 2, 3))
ifelse(
  env == 1, 
  setwd('multistateModel/funcTest/rstan_infoOb'),
  ifelse(env == 2, setwd('/home/lowell_aic/cuhk_aic_collaboration'),
         setwd('D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/informativeObs')))
cat("wd =", getwd(), "\n")

nCores <- detectCores()
# decide number of available CPU cores



# Functions ----
simulate_subject_cov <- function(
    Q_base,            # base transition intensity
    lambda_base,       # state-specific observation intensity
    age,               # age of the subject
    sex,               # sex of the subject
    beta_age_12,       # effect of age on 1->2 transition
    beta_sex_l3,       # effect of sex on observation intensity in state 3
    max_follow = 3650  # follow-up limit
) {
  current <- sample(1:4, 1)  
  t <- 0; last_t <- 0; last_s <- current
  records <- list()
  # Initiate from time 0 and random state in 1-4.
  
  repeat { # repeat transition over 3650 times
    # Generate subject-specific transition intensity matrix Q
    Q <- Q_base
    Q[1, 2] <- Q_base[1, 2] * exp(beta_age_12 * age) 
    # age only influence 1→2 transition intensity in simulated data
    Q[1, 1] <- -sum(Q[1, -1])                        # fix diagonal
    
    # Generate subject-specific observation intensity
    lambda <- lambda_base
    lambda[3] <- lambda_base[3] * exp(beta_sex_l3 * sex) # λ3 depends on sex
    
    
    q_out <- -Q[current, current] # probability of moving out from current state 
    total <- q_out + lambda[current] # total intensity of event
    
    if (total <= 0 || current == 5 || t >= max_follow) break
    # Stop conditions: death/time limit reached
    
    dt <- rexp(1, total) # Determine time until next event using exponential distribution
    t_next <- t + dt
    
    # Handle right censoring
    if (t_next >= max_follow) {
      records[[length(records)+1]] <-
        list(dt = max_follow-last_t, s0 = last_s, s1 = last_s, event_type = 3)
      break
    }
    
    # Decide if the event is observation or transition 
    if (runif(1) < lambda[current] / total) {
      records[[length(records) + 1]] <-
        list(dt = t_next-last_t, s0 = last_s, s1 = current, event_type = 1)
      last_s <- current
      last_t <- t_next
      t <- t_next
    } else {
      p <- Q[current, ] 
      p[current] <- 0
      p <- p/sum(p)
      new <- sample(1:5,1,prob=p)
      t <- t_next
      
      if (new == 5) {
        records[[length(records) + 1]] <-
          list(dt = t-last_t, s0 = last_s, s1 = 5, event_type = 2)
        break} else {current <- new}
    }
  }
  
  # Fall back for subjects with no recorded events
  if (length(records) == 0)
    records[[1]] <- list(
      dt = max_follow, s0 = current, s1 = current, event_type = 3)
  
  return(records)
}



# Data simulation ----
#### Data parameters ####
N <- 100000    # number of subjects
print(paste0('N = ', N))

# population parameters
age <- scale(rnorm(N, 70, 10))         # centered & scaled age
sex <- rbinom(N, 1, 0.45)              # 45% male = 1

# multi-state model parameters: transition intensity, observation probability 
# covariate-dependent transition intensity
# covariate-dependent observation probability
Q_base <- matrix(0,5,5)
Q_base[1,2]<-exp(-6.0); Q_base[1,3]<-exp(-6.5); Q_base[1,5]<-exp(-8.5)
Q_base[2,1]<-exp(-5.5); Q_base[2,4]<-exp(-6.0); Q_base[2,5]<-exp(-8.0)
Q_base[3,1]<-exp(-7.0); Q_base[3,4]<-exp(-5.0); Q_base[3,5]<-exp(-4.0)
Q_base[4,2]<-exp(-6.5); Q_base[4,3]<-exp(-7.0); Q_base[4,5]<-exp(-7.5)
diag(Q_base)<- -rowSums(Q_base)

lambda_base <- c(exp(-8.5),exp(-5),exp(-5),exp(-5),0)

beta_age_12 <- 0.50
beta_sex_l3 <- 0.60



#### Data generation ####
t0 <- Sys.time()
df <- mclapply(1:N, function(i) {
  do.call(rbind, lapply(simulate_subject_cov(
    Q_base, lambda_base, age[i], sex[i], beta_age_12, beta_sex_l3),
    function(r) data.frame(dt = r$dt, s0 = r$s0, s1 = r$s1,
                           event_type = r$event_type,
                           age = age[i], sex = sex[i])))
}, mc.cores = nCores - 2)
df <- do.call(rbind, df)

dim(df)
head(df)

write.csv(df, 'simData.csv')
# df <- read.csv('simData.csv')
t1 <- Sys.time()
t1 - t0



# Formatting data into a list for CmdStan ----
stan_data <- list(
  K          = nrow(df),
  s0         = df$s0,
  s1         = df$s1,
  event_type = df$event_type,
  dt         = df$dt,
  count      = rep(1,nrow(df)),
  group_id   = rep(1,nrow(df)),     # unused
  age        = df$age,              # centered/scaled
  sex        = df$sex               # 0/1
)



# Model loading ----
# cmdstanr::install_cmdstan(dir = "cmdstan")
cmdstanPath <- ifelse(
  env == 1, '/cmdstan/cmdstan-2.37.0',
  ifelse(env == 2, '/cmdstan/cmdstan-2.37.0', 
         '/cmdstan/cmdstan-2.37.0'))
cmdstanr::set_cmdstan_path(cmdstanPath)
cmdstanr::cmdstan_path()
mod <- cmdstan_model("msmReduce.stan", cpp_options = list(stan_threads = TRUE))
Sys.setenv(STAN_NUM_THREADS = nCores - 2)



# Execute multistate model ----
t0 <- Sys.time()

# Initial values for the sampler
init_fun <- function() {
  list(
    log_q      = rep(-8, 12),   # small transition intensity
    log_lambda = rep(-8, 4),    # small visit rates
    bT_age = rep(-5, 12),       # age-transition intensity
    bT_sex = rep(-5, 12)        # sex-observation probability
  )
}

# Run the model
fit <- mod$sample(
  data = stan_data,
  iter_warmup = 500,
  iter_sampling = 1000,
  chains = 1,   # Use 1 chain for speed
  threads_per_chain = nCores - 2,
  init = init_fun
)
t1 <- Sys.time()
t1 - t0


draws <- fit$draws()
df_draws <- as_draws_df(draws)
head(df_draws)
write.csv(df_draws, 'drawschain.csv', row.names = F)
q()


