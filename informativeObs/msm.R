### msm NUTS ####
# Preparation ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
if(getwd() != 'D:/NUS Dropbox/Xiangyuan Huang/github/multistateModel/rstan'){
  setwd('multistateModel/informativeObs')
}
print(getwd())
print(Sys.time())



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
library(RhpcBLASctl)



# Data Loading ----
follow <- read.csv('store/hkd.csv') %>%
  arrange(id, day) 

followLag <- follow %>%
  filter(visitNew, state0 != 5) %>%
  group_by(id) %>% 
  mutate(
    age = round(age, 0),
    day0 = lag(day, 1),
    state0 = lag(stateNew, 1),
    state1 = stateNew,
    day0 = lag(day, 1),
    day1 = day,
    dt = day - day0) %>%
  filter(!is.na(dt)) %>%
  ungroup



# Data group ----
dfG <- followLag %>% 
  mutate(age = (age - mean(age))/(1000*sd(age)),
         sex = sex/1000) %>%
  arrange(age, sex, dt) %>%
  group_by(age, sex, dt)
dfG$group_id = group_indices(dfG)
dfG %<>% group_by(group_id, state0, state1) %>%
  mutate(count = n()) %>%
  distinct(group_id, state0, state1, .keep_all = T) 

# dfG <- dfG[1:5000, ]



# Function loading ----
sourceCpp('msm-NUTS.cpp')



# Calculation ----
# detach(dfG)
print(dim(dfG))
attach(dfG)
cov <- cbind(sex, age)

logpara = rep(-10, 18)



# sum loglikelihood
t0 <- Sys.time()
sumLoglikPost(logpara,
       group_id,
       state0,
       state1,
       dt,
       count, cov)
t1 <- Sys.time()
t1 - t0


# grad loklikelihood
t0 <- Sys.time()
grad_loglik(logpara,
            group_id,
            state0,
            state1,
            dt,
            count, cov)
t1 <- Sys.time()
t1 - t0


t0 <- Sys.time()
res <- nuts_sampler(logpara, n_iter = 1000,
             group_id, state0, state1, dt, count, cov,
             max_depth = 5, step_size = 0.001)
t1 <- Sys.time()
t1 - t0


write.csv(res, 'resNUTS.csv')
print(Sys.time())


print(res)