functions {
  real partial_sum(array[] int s0_slice,
                   int start, int end,
                   array[] int s1,
                   array[] int event_type,
                   vector dt,
                   vector count,
                   // we keep group_id in data but do not use it here
                   array[] int group_id,
                   vector age,
                   array[] int sex,
                   matrix Q_base,
                   vector lambda_base,
                   real log_q1,          // baseline log q_{1,2}
                   real beta_age_12,     // age effect on 1->2
                   real beta_sex_l3) {   // sex effect on λ3

    real lp = 0;

    for (k in start:end) {
      int idx = k - start + 1;

      // --- build subject-specific Q_k and lambda_k ---
      matrix[5,5] Q_k = Q_base;
      vector[5]   lambda_k = lambda_base;
      matrix[5,5] A_k;
      matrix[5,5] P_k;

      // age-dependent 1->2 intensity
      real q12_k = exp(log_q1 + beta_age_12 * age[k]);
      Q_k[1,2] = q12_k;
      // recompute diagonal for row 1
      Q_k[1,1] = - (Q_k[1,2] + Q_k[1,3] + Q_k[1,5]);

      // sex-dependent λ3
      lambda_k[3] = lambda_base[3] * exp(beta_sex_l3 * sex[k]);

      // killed generator A_k = Q_k - diag(lambda_k) in alive states
      A_k = Q_k;
      for (i in 1:4)
        A_k[i,i] -= lambda_k[i];

      // transition probabilities over dt[k]
      P_k = matrix_exp(A_k * dt[k]);

      row_vector[5] rowP = P_k[s0_slice[idx]];
      real contrib;

      // VISIT
      if (event_type[k] == 1) {
        contrib =
          log(fmax(rowP[s1[k]], 1e-16)) +
          log(fmax(lambda_k[s1[k]], 1e-16));
      }
      // DEATH
      else if (event_type[k] == 2) {
        real death_mass = 0;
        for (j in 1:4)
          death_mass += rowP[j] * Q_k[j,5];
        contrib = log(fmax(death_mass, 1e-16));
      }
      // CENSOR
      else {
        real surv_mass = rowP[1] + rowP[2] + rowP[3] + rowP[4];
        contrib = log(fmax(surv_mass, 1e-16));
      }

      lp += count[k] * contrib;
    }

    return lp;
  }
}

data {
  int<lower=1> K;
  array[K] int<lower=1,upper=5> s0;
  array[K] int<lower=1,upper=5> s1;
  array[K] int<lower=1,upper=3> event_type;  // 1=visit, 2=death, 3=censor
  vector<lower=0>[K] dt;
  vector<lower=1>[K] count;
  array[K] int group_id;            // kept for compatibility, not used here

  vector[K] age;                    // ideally centered
  array[K] int<lower=0,upper=1> sex; // 0=female, 1=male
}

parameters {
  vector<lower=-12,upper=4>[12] log_q;
  vector<lower=-10,upper=3>[4]  log_lambda;

  real beta_age_12;   // effect on 1->2
  real beta_sex_l3;   // effect on λ3
}

transformed parameters {
  matrix[5,5] Q_base = rep_matrix(0.0, 5, 5);
  vector[5]   lambda_base;
  vector[12]  q = exp(log_q);

  // Base generator (without covariates)
  Q_base[1,2] = q[1]; Q_base[1,3] = q[2]; Q_base[1,5] = q[3];
  Q_base[2,1] = q[4]; Q_base[2,4] = q[5]; Q_base[2,5] = q[6];
  Q_base[3,1] = q[7]; Q_base[3,4] = q[8]; Q_base[3,5] = q[9];
  Q_base[4,2] = q[10]; Q_base[4,3] = q[11]; Q_base[4,5] = q[12];

  for (i in 1:5)
    Q_base[i,i] = -sum(Q_base[i,]);

  // Baseline lambdas (no covariates)
  for (i in 1:4)
    lambda_base[i] = exp(log_lambda[i]);
  lambda_base[5] = 0;
}

model {
  // Simple priors (tune as you like)
  log_q      ~ normal(-5, 1);
  log_lambda ~ normal(-4, 1);
  beta_age_12 ~ normal(0, 1);
  beta_sex_l3 ~ normal(0, 1);

  target += reduce_sum(
    partial_sum,
    s0,
    1,
    s1, event_type, dt, count,
    group_id,
    age, sex,
    Q_base, lambda_base,
    log_q[1], beta_age_12, beta_sex_l3
  );
}
