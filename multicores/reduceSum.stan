functions {
  real partial_sum(int[] slice_idx,
                   int start, int end,
                   vector y,
                   real mu, real sigma) {
    return normal_lpdf(y[slice_idx[start:end]] | mu, sigma);
  }
}
data {
  int<lower=1> N;
  vector[N] y;
  int<lower=1,upper=N> y_index[N];   // define 1:N explicitly
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ cauchy(0, 2.5);
  
  int grainsize = 100;
  target += reduce_sum(partial_sum, y_index, grainsize, y, mu, sigma);
}
