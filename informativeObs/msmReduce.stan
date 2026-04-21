functions {
  real partial_sum(array[] int s0_slice,
                   int start, int end,
                   array[] int s1,
                   array[] int event_type,
                   vector dt,
                   vector count,       
                   // to speed up model execution, combine repeated rows into one, 
                   // and assign number of repeated rows to weight
                   array[] int group_id, // keep group_id, but not use it
                   vector age,
                   array[] int sex,
                   vector log_q,
                   vector bT_age,  // same length as log_q
                   vector log_lambda,
                   vector bO_sex) {  // same length as lambda

    real lp = 0;

    for (k in start:end) {  
      // go through all the participants in current chunk and calculate sum loglike
      int idx = k - start + 1;
      
      // --- build subject-specific Q_k and lambda_k ---
      matrix[5,5] Q_k = rep_matrix(0.0, 5, 5);
      vector[5] lambda_k = rep_vector(0.0, 5);
      matrix[5,5] A_k;
      matrix[5,5] P_k;
      
      real a  = age[k];
      real b = sex[k];
      
      // age-dependent transition intensity
      Q_k[1,2] = exp(log_q[1] + bT_age[1] * a);
      Q_k[1,3] = exp(log_q[2]  + bT_age[2]  * a);
      Q_k[1,5] = exp(log_q[3]  + bT_age[3]  * a);
      Q_k[2,1] = exp(log_q[4]  + bT_age[4]  * a);
      Q_k[2,4] = exp(log_q[5]  + bT_age[5]  * a);
      Q_k[2,5] = exp(log_q[6]  + bT_age[6]  * a);
      Q_k[3,1] = exp(log_q[7]  + bT_age[7]  * a);
      Q_k[3,4] = exp(log_q[8]  + bT_age[8]  * a);
      Q_k[3,5] = exp(log_q[9]  + bT_age[9]  * a);
      Q_k[4,2] = exp(log_q[10] + bT_age[10] * a);
      Q_k[4,3] = exp(log_q[11] + bT_age[11] * a);
      Q_k[4,5] = exp(log_q[12] + bT_age[12] * a);
      
      Q_k[1,1] = - (Q_k[1,2] + Q_k[1,3] + Q_k[1,5]);
      Q_k[2,2] = - (Q_k[2,1] + Q_k[2,4] + Q_k[2,5]);
      Q_k[3,3] = - (Q_k[3,1] + Q_k[3,4] + Q_k[3,5]);
      Q_k[4,4] = - (Q_k[4,2] + Q_k[4,3] + Q_k[4,5]);
      
      // sex dependent observation probability
      lambda_k[1] = exp(log_lambda[1] + bO_sex[1] * b);
      lambda_k[2] = exp(log_lambda[2] + bO_sex[2] * b);
      lambda_k[3] = exp(log_lambda[3] + bO_sex[3] * b);
      lambda_k[4] = exp(log_lambda[4] + bO_sex[4] * b);
      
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
        log(fmax(rowP[s1[k]], 1e-32)) +
        log(fmax(lambda_k[s1[k]], 1e-32));
      }
      // DEATH
      else if (event_type[k] == 2) {
        real death_mass = 0;
        for (j in 1:4)
        death_mass += rowP[j] * Q_k[j,5];
        contrib = log(fmax(death_mass, 1e-32));
      }
      // CENSOR
      else {
        real surv_mass = rowP[1] + rowP[2] + rowP[3] + rowP[4];
        contrib = log(fmax(surv_mass, 1e-32));
      }
      
      lp += count[k] * contrib;
    }
    
    return lp;
                   }
}

data {
  int<lower = 1> K;
  array[K] int<lower = 1,upper = 5> s0;
  array[K] int<lower = 1,upper = 5> s1;
  array[K] int<lower = 1,upper = 3> event_type;  // 1=visit, 2=death, 3=censor
  vector<lower = 0>[K] dt;
  vector<lower = 1>[K] count;
  array[K] int group_id;            // kept for compatibility, not used here

  vector[K] age;                    // ideally centered
  array[K] int<lower=0,upper=1> sex; // 0=female, 1=male
}

parameters {
  vector<lower = -12,upper = 4>[12] log_q;
  vector<lower = -10,upper = 3>[4]  log_lambda;

  vector[12] bT_age;  
  vector[4] bO_sex;   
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
  // Simple priors
  log_q      ~ normal(-5, 1);
  log_lambda ~ normal(-4, 1);
  bT_age ~ normal(0, 1);
  bO_sex ~ normal(0, 1);

  target += reduce_sum(
    partial_sum,
    s0,
    1,
    s1, event_type, dt, count,
    group_id, age, sex,
    log_q, bT_age,
    log_lambda, bO_sex);
}
