# Iteration inspection ----
rm(list = ls())
# setwd('D:/NUS Dropbox/Xiangyuan Huang/github/')
setwd('multistateModel/parallel')



# Library ----
library(cowplot)
library(ggplot2)
library(magrittr)
library(rstan)
library(tidyverse)



# Load results ----
logpara <- read.csv('mcmc-sample.csv')

paraL <- logpara %>% mutate(index = 1:nrow(logpara)) %>%
  pivot_longer(cols = c(V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12))

ggplot(data = paraL, aes(x = index, y = value, group = name)) +
  geom_line(aes(col = name), alpha = 0.5)




# Result Loading ----
temp <- readRDS('result/0916fit4.rds')
modelpar <- summary(temp)$summary
modelpar <- modelpar[!is.na(modelpar[, 'se_mean']), ]
po <- rstan::extract(temp, inc_warmup = FALSE)
min(modelpar[, 'n_eff'], na.rm = T)
max(modelpar[, 'Rhat'], na.rm = T)
trace_name <- rownames(modelpar[1:12, ])

for (par in trace_name){
  po_trace <- rstan:::extract(temp, inc_warmup = TRUE, 
                              permuted = FALSE, pars = par)
  bayesplot:::color_scheme_set('mix-blue-pink')
  trace <- bayesplot:::mcmc_trace(po_trace, n_warmup = 500) +
    theme(legend.position = 'bottom')

  po_traceNOW <- rstan:::extract(temp, inc_warmup = FALSE, 
                                 permuted = FALSE, pars = par)
  bayesplot:::color_scheme_set('mix-blue-pink')
  trace2 <- bayesplot:::mcmc_trace(po_traceNOW, n_warmup = 0) +
    theme(legend.position = 'none') +
    labs(y = '')
  
  trace + draw_plot(trace2, x = 500, vjust = -0.2, 
                    height = max(po_trace)*0.7, width = 1500)

    ggsave(paste0('convergence/fit4', par, '.tiff'), 
         dpi = 300, width = 10, height = 8)
}


