# informative observation will bias the results.
# continuous observation, even interval, and random interval will not bias the 
#   transition intensities



# RSTAN transition model ----
# Run multistate model with rstan ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
setwd('multistateModel/rstanMSM/')
print(getwd())



# Library ----
library(expm)
library(magrittr)
library(tidyverse)
library(tidyr)
library(dplyr)
library(msm)
library(rstan)



# Data Loading ----
cohort <- read.csv('dataMil/cohortInit.csv')
history <- read.csv('dataMil/history.csv')
# 222


#### Data combine ####
cohort %<>% dplyr::select(-state0)
history %<>% filter(!is.na(id)) %>% 
  left_join(cohort, by = 'id') %>%
  mutate(age0 = age + time0/365,
         age1 = age + time1/365,
         stateE = ifelse(time1 > 3650, state0, state1),
         timeE = pmin(time1, 3650),
         time0 = floor(time0),
         timeE = floor(timeE))


# MSM model ----
Q <- rbind(c(0, 1, 1, 0, 1),
           c(1, 0, 0, 1, 1),
           c(1, 0, 0, 1, 1),
           c(0, 1, 1, 0, 1),
           c(0,0,0,0,0))

model <- msm(data = followRS,
             stateNew ~ day,
             subject = id,
             qmatrix = Q,
             gen.inits = TRUE,
             control = list(fnscale = 100))
model



# RSTAN preparation ----
CTMT <- stan_model("msmModelLOG.stan")
CTMTs <- stan_model("msmModel.stan")


# continuous observation ----
followRS <- history %>% filter(id < 10) %>%
  mutate(timeE = timeE + 1,
         dur = timeE - time0,
         timeE2 = time0 + pmin(dur, 2000))

N <- nrow(followRS)
P <- 2
X <- as.matrix(followRS[,c('sex', 'age0')])
t0 <- followRS$time0
t1 <- followRS$timeE2
y0 <- followRS$state0
y1 <- followRS$stateE

df_fl <- list(N = N, P = P, X = X, t0 = t0, t1 = t1,
              s0 = y0, s1 = y1)

fit1 <- sampling(CTMTs,
                 data = df_fl,
                 iter = 500,
                 warmup = 200,
                 chains = 1,
                 cores = 1,
                 seed = 321)

saveRDS(fit1, file = "sampling/fit1.rds")
pars=c('loga12', 'loga13', 'loga15', "loga21", "loga24", 'loga25',
       'loga31', 'loga34', 'loga35', 'loga42', 'loga43', 'loga45')
print(fit1, pars = pars, digits = 4)
q()



# even-interval observation ----
followRS <- follow %>%
  rename(day1 = day, state1 = stateNew) %>%
  filter(day1 %% 2 == 1) %>%
  group_by(id) %>%
  mutate(state0 = lag(state1, 1), day0 = lag(day1, 1)) %>%
  filter(!is.na(day0)) %>%
  dplyr::select(id, age, sex, day0, day1, state0, state1) %>%
  ungroup

N <- nrow(followRS)
P <- 2

X <- as.matrix(followRS[,c('sex', 'age')])
t0 <- followRS$day0
t1 <- followRS$day1
y0 <- followRS$state0
y1 <- followRS$state1

df_fl <- list(N = N, P = P, X = X, t0 = t0, t1 = t1,
              s0 = y0, s1 = y1)

fit2 <- sampling(CTMT,
                data = df_fl,
                iter = 500,
                warmup = 200,
                chains = 4,
                cores = 4,
                seed = 321)
saveRDS(fit2, file = "sampling/fit2.rds")
pars=c('a12', 'a13', 'a15', "a21", "a24", 'a25',
       'a31', 'a34', 'a35', 'a42', 'a43', 'a45')
print(fit2, pars = pars, digits = 4)



# random-interval observation ----
followRS <- follow %>%
  rename(day1 = day, state1 = stateNew) %>%
  rowwise() %>%
  mutate(select = runif(1, min = 0, max = 1)) %>%
  filter(select < 0.6) %>%
  group_by(id) %>%
  mutate(state0 = lag(state1, 1), day0 = lag(day1, 1)) %>%
  filter(!is.na(day0)) %>%
  dplyr::select(id, age, sex, day0, day1, state0, state1) %>%
  ungroup

N <- nrow(followRS)
P <- 2

X <- as.matrix(followRS[,c('sex', 'age')])
t0 <- followRS$day0
t1 <- followRS$day1
y0 <- followRS$state0
y1 <- followRS$state1

df_fl <- list(N = N, P = P, X = X, t0 = t0, t1 = t1,
              s0 = y0, s1 = y1)

fit3 <- sampling(CTMT,
                 data = df_fl,
                 iter = 500,
                 warmup = 200,
                 chains = 4,
                 cores = 4,
                 seed = 321)
saveRDS(fit3, file = "sampling/fit3.rds")
pars=c('a12', 'a13', 'a15', "a21", "a24", 'a25',
       'a31', 'a34', 'a35', 'a42', 'a43', 'a45')
print(fit3, pars = pars, digits = 4)



# selective observation ----
followRS <- follow %>% 
  filter(visitNew) %>%
  rename(day1 = day, state1 = stateNew) %>%
  group_by(id) %>%
  mutate(state0 = lag(state1, 1), day0 = lag(day1, 1)) %>%
  filter(!is.na(day0)) %>%
  dplyr::select(id, age, sex, day0, day1, state0, state1) %>%
  ungroup

N <- nrow(followRS)
P <- 2

X <- as.matrix(followRS[,c('sex', 'age')])
t0 <- followRS$day0
t1 <- followRS$day1
y0 <- followRS$state0
y1 <- followRS$state1

df_fl <- list(N = N, P = P, X = X, t0 = t0, t1 = t1, 
              s0 = y0, s1 = y1)

fit4 <- sampling(CTMT,
                 data = df_fl,
                 iter = 500,
                 warmup = 200,
                 chains = 4,
                 cores = 4,
                 seed = 321)
saveRDS(fit4, file = "sampling/fit4.rds")
pars=c('a12', 'a13', 'a15', "a21", "a24", 'a25', 
       'a31', 'a34', 'a35', 'a42', 'a43', 'a45')
print(fit4, pars = pars, digits = 4)