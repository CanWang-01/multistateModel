library(cmdstanr)
library(expm)
library(tidyverse)
library(magrittr)
library(posterior)


# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if (getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan') {
  setwd('multistateModel/funcTest/rstan_infoOb')
}
cat("wd =", getwd(), "\n")

if (TRUE) {
  
  simulate_subject_cov <- function(Q_base, lambda_base,
                                   age, sex,
                                   beta_age_12, beta_sex_l3,
                                   max_follow = 3650) {
    
    current <- sample(1:4,1)
    t <- 0; last_t <- 0; last_s <- current
    records <- list()
    
    repeat {
      
      # ------- SUBJECT-SPECIFIC Q --------
      Q <- Q_base
      Q[1,2] <- Q_base[1,2] * exp(beta_age_12 * age) # age applies only to 1→2
      Q[1,1] <- -sum(Q[1, -1])                        # fix diagonal
      
      # ------- SUBJECT-SPECIFIC LAMBDA ---
      lambda <- lambda_base
      lambda[3] <- lambda_base[3] * exp(beta_sex_l3 * sex) # λ3 depends on sex
      
      q_out <- -Q[current,current] 
      total <- q_out + lambda[current]
      
      if (total <= 0 || current == 5 || t >= max_follow) break
      
      dt <- rexp(1,total)
      t_next <- t + dt
      
      # CENSOR
      if (t_next >= max_follow) {
        records[[length(records)+1]] <-
          list(dt=max_follow-last_t, s0=last_s, s1=last_s, event_type=3)
        break
      }
      
      # OBSERVATION?
      if (runif(1) < lambda[current] / total) {
        records[[length(records)+1]] <-
          list(dt=t_next-last_t, s0=last_s, s1=current, event_type=1)
        last_s <- current; last_t <- t_next; t <- t_next
        
      } else {
        # TRANSITION
        p <- Q[current,]; p[current] <- 0; p<-p/sum(p)
        new <- sample(1:5,1,prob=p)
        t <- t_next
        
        if (new == 5) {
          records[[length(records)+1]] <-
            list(dt=t-last_t, s0=last_s, s1=5, event_type=2)
          break
        } else current <- new
      }
    }
    
    # fallback
    if (length(records)==0)
      records[[1]] <- list(dt=max_follow,s0=current,s1=current,event_type=3)
    
    return(records)
  }
  
  
  #### ####  GENERATE FULL DATASET  #### ####
  
  N <- 200000    # number of subjects
  
  # ----- covariates (MUST MATCH Stan input) -----
  age <- scale(rnorm(N,70,10))         # centered & scaled age
  sex <- rbinom(N,1,0.45)              # 45% male = 1
  
  # ----- TRUE underlying Q + lambda (baseline) -----
  Q_base <- matrix(0,5,5)
  Q_base[1,2]<-exp(-6.0); Q_base[1,3]<-exp(-6.5); Q_base[1,5]<-exp(-8.5)
  Q_base[2,1]<-exp(-5.5); Q_base[2,4]<-exp(-6.0); Q_base[2,5]<-exp(-8.0)
  Q_base[3,1]<-exp(-7.0); Q_base[3,4]<-exp(-5.0); Q_base[3,5]<-exp(-4.0)
  Q_base[4,2]<-exp(-6.5); Q_base[4,3]<-exp(-7.0); Q_base[4,5]<-exp(-7.5)
  diag(Q_base)<- -rowSums(Q_base)
  
  lambda_base <- c(exp(-8.5),exp(-5),exp(-5),exp(-5),0)
  
  # TRUE effects (recoverable in Stan)
  beta_age_12 <- 0.50
  beta_sex_l3 <- 0.60
  
  
  #### Generate long-format event sequence per subject ####
  
  df <- do.call(rbind,
                lapply(1:N,function(i)
                  do.call(rbind,lapply(simulate_subject_cov(
                    Q_base,lambda_base,age[i],sex[i],beta_age_12,beta_sex_l3),
                    function(r) data.frame(dt=r$dt,s0=r$s0,s1=r$s1,
                                           event_type=r$event_type,
                                           age=age[i],sex=sex[i])
                  ))))
}
dim(df)
head(df)

# Stan data preparation ----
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
cmdstanr::set_cmdstan_path("/home/users/nus/huangxy/multistateModel/funcTest/rstan_infoOb/cmdstan/cmdstan-2.37.0")
# cmdstanr::set_cmdstan_path("cmdstan/cmdstan-2.37.0")
cmdstanr::cmdstan_path()
mod <- cmdstan_model("msmReduce.stan", cpp_options = list(stan_threads = TRUE))
Sys.setenv(STAN_NUM_THREADS = 100)



# Multistate model ----
t0 <- Sys.time()
init_fun <- function() {
  list(
    log_q      = rep(-8, 12),   # small transition rates
    log_lambda = rep(-8, 4)     # small visit rates
  )
}

fit <- mod$sample(
  data = stan_data,
  iter_warmup = 300,
  iter_sampling = 1000,
  chains = 1,
  threads_per_chain = 100,
  init = init_fun
)
t1 <- Sys.time()
t1 - t0


draws <- fit$draws()
df_draws <- as_draws_df(draws)
head(df_draws)
write.csv(df_draws, 'drawschain2.csv', row.names = F)
q()



# Preparation ----
library(cmdstanr)
library(dplyr)
library(expm)
library(posterior)

set.seed(2025)
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
setwd('multistateModel/funcTest/rstan_infoOb')



# Data generation parameters ----
# Transition matrix
Q <- matrix(0, 5, 5)
Q[1,2] <- exp(-4.1); Q[1,3] <- exp(-5.6); Q[1,5] <- exp(-9.8)
Q[2,1] <- exp(-3.1); Q[2,4] <- exp(-4.0); Q[2,5] <- exp(-6.9)
Q[3,1] <- exp(-5.1); Q[3,4] <- exp(-2.2); Q[3,5] <- exp(-8.6)
Q[4,1] <- exp(-4.0); Q[4,2] <- exp(-7.1); Q[4,5] <- exp(-7.8) 
diag(Q) <- -rowSums(Q)

# Observation probability
lambda_true <- c(exp(-5.0), exp(-5.0), exp(-5.0), exp(-5.0), 0) # State 5 will be observed on same day

safe_rexp <- function(n, rate) ifelse(rate > 0 & !is.na(rate), rexp(n, rate), Inf)



# Data generation ----
K <- 1000000
s0 <- integer(K)
s1 <- integer(K)
dt <- numeric(K)
event_type <- integer(K)
group_id <- integer(K)

A <- Q - diag(lambda_true)   # killed generator

for (k in seq_len(K)) {
  i <- sample(1:4, 1)           # start state in 1..4
  s0[k] <- i
  group_id[k] <- i
  
  q_out  <- -Q[i,i]             # > 0 for rows 1..4
  t_trans <- safe_rexp(1, q_out)
  t_obs   <- safe_rexp(1, lambda_true[i])
  
  if (is.infinite(t_obs) && is.infinite(t_trans)) {
    dt[k] <- 0
    s1[k] <- i
    event_type[k] <- 3L
    next
  }
  
  if (t_obs < t_trans) {   # Observed visit first
    dt[k] <- t_obs
    S <- expm(A * dt[k])               # S(t) = exp((Q - Λ) t)
    rowP <- S[i, ]
    w <- rowP[1:4] * lambda_true[1:4]  # obs density weights
    s1[k] <- sample(1:4, 1, prob = w / sum(w))
    event_type[k] <- 1L
  } else {   # True transition first
    dt[k] <- t_trans
    probs <- Q[i, ]
    probs[i] <- 0
    probs <- probs / sum(probs)
    j <- sample(1:5, 1, prob = probs)
    
    if (j == 5) {
      s1[k] <- 5L
      event_type[k] <- 2L  # death before observation
    } else {
      s1[k] <- 1L
      event_type[k] <- 3L  # unobserved transition -> censor
    }
  }
}


dat <- list(
  K = K,
  s0 = s0,
  s1 = s1,
  dt = dt,
  event_type = event_type,
  group_id = group_id,
  Ngroup = length(unique(group_id)),
  count = rep(1.0, K)  # include if msmReduce.stan expects it
)
print('ready')


# -----------------------------
# Fit with cmdstanr
# -----------------------------


fit <- mod$sample(
  data = dat,
  iter_warmup = 20,
  iter_sampling = 20,
  chains = 1,
  parallel_chains = 1,
  threads_per_chain = 16,
  seed = 2025
)

# -----------------------------
# Summaries vs truth
# -----------------------------
draws <- as_draws_df(fit$draws())
draws
# write.csv(draws, file = "draws_output.csv", row.names = FALSE)


q()

# Order of log_q parameters must match q_true_log order above
sum_q <- summarise_draws(fit$draws("log_q")) %>%
  mutate(
    param = paste0("log_q[", seq_along(q_true_log), "]"),
    true_log = q_true_log,
    true = exp(q_true_log),
    mean_est_log = mean,
    mean_est = exp(mean),
    diff_log = mean - true_log,
    diff = exp(mean) - exp(true_log)
  )

# lambdas: model has log_lambda[1:4] for alive states
sum_lam <- summarise_draws(fit$draws("log_lambda")) %>%
  mutate(
    param = paste0("log_lambda[", seq_along(lambda_true_log), "]"),
    true_log = lambda_true_log,
    true = exp(true_log),
    mean_est_log = mean,
    mean_est = exp(mean),
    diff_log = mean - true_log,
    diff = exp(mean) - exp(true_log)
  )

# Save if desired
# write.csv(draws, "draws_output.csv", row.names = FALSE)
# write.csv(sum_q, "summary_q_vs_true.csv", row.names = FALSE)
# write.csv(sum_lam, "summary_lambda_vs_true.csv", row.names = FALSE)

print(head(sum_q, 6))
print(sum_lam)
