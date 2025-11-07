// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using namespace Rcpp;
using namespace arma;



// ---- helper: build Q matrix ----
mat build_Q(const vec &q) {
  mat Q(5, 5, fill::zeros);
  double r12=q[0],r13=q[1],r15=q[2];
  double r21=q[3],r24=q[4],r25=q[5];
  double r31=q[6],r34=q[7],r35=q[8];
  double r42=q[9],r43=q[10],r45=q[11];
  Q(0,1)=r12; Q(0,2)=r13; Q(0,4)=r15; Q(0,0)=-(r12+r13+r15);
  Q(1,0)=r21; Q(1,3)=r24; Q(1,4)=r25; Q(1,1)=-(r21+r24+r25);
  Q(2,0)=r31; Q(2,3)=r34; Q(2,4)=r35; Q(2,2)=-(r31+r34+r35);
  Q(3,1)=r42; Q(3,2)=r43; Q(3,4)=r45; Q(3,3)=-(r42+r43+r45);
  return Q;
}


// [[Rcpp::export]]
double sumLoglikPost(NumericVector theta, IntegerVector group,
                     IntegerVector state0, IntegerVector state1,
                     NumericVector dt, NumericVector count,
                     NumericMatrix cov) {
  int n = group.size();
  
  // Loglikelihood
  // Initialize previous group
  int prev_gid = -999;
  mat transP(5, 5, fill::zeros);
  vec lambda(5, fill::zeros);
  
  double loglik = 0.0;
  
  // Main loop
  for (int i = 0; i < n; ++i) {
    int gid = group[i];
    // compute new transition matrix only if group changes
    if (gid != prev_gid) {
      double dti = dt[i];
      
      vec beta = theta[Range(16, 17)];
      
      lambda(0) = theta(12);
      lambda(1) = theta(13);
      lambda(2) = theta(14);
      lambda(3) = theta(15);
      lambda = exp(lambda);
      
      vec q = theta[Range(0,11)];
      // q += cov(i, 0)*beta(0) + cov(i, 1)*beta(1);
      q = exp(q);
      
      
      mat Q = build_Q(q);
      mat L = diagmat(lambda);
      L(4,4) = 1;
      mat A = Q - L;
      transP = expmat(A * dti);
      prev_gid = gid;
    }
    
    int s0 = state0[i] - 1;
    int s1 = state1[i] - 1;
    double w = count[i];
    
    double p;
    if (s1 == 4) {
      p = transP(s0, 4);
    } else {
      p = transP(s0, s1) * lambda(s1);
    }
    
    if (!(p > 0.0) || !std::isfinite(p)) p = 1e-150;
    loglik += w * std::log(p);
  }
  
  
  // log prior
  double lp = 0.0;
  
  for (int j = 0; j < 12; ++j)
    lp += -0.5 * (theta[j] * theta[j]) / 4;  // specify the standard deviation
  for (int j = 12; j < 16; ++j)
    lp += -0.5 * (theta[j] * theta[j]) / 4;
  for (int j = 16; j < 18; ++j)
    lp += -0.5 * (theta[j] * theta[j]) / 4;
  
  
  return loglik + lp;
}





// [[Rcpp::export]]
NumericVector grad_loglik(NumericVector theta,
                          IntegerVector group,
                          IntegerVector state0,
                          IntegerVector state1,
                          NumericVector dt,
                          NumericVector count,
                          NumericMatrix cov) {
  double eps = 0.00001;
  
  int p = theta.size();
  NumericVector grad(p);
  
  // baseline log-likelihood
  double f0 = sumLoglikPost(theta, group, state0, state1, dt, count, cov);
  
  for (int j = 0; j < p; ++j) {
    NumericVector theta_eps = clone(theta);
    theta_eps[j] += eps;
    
    double fp = sumLoglikPost(theta_eps, group, state0, state1, dt, count, cov);
    // theta_eps[j] -= 2*eps;
    // double fm = sumLoglikPost(theta_eps, group, state0, state1, dt, count, cov);
    grad[j] = (fp - f0) / (eps);  // numerical derivative
  }
  
  return grad;
}



// ----------------------------
// Leapfrog integrator
// ----------------------------
// ----------------------------
// Leapfrog integrator (uniform step size)
// ----------------------------
void leapfrog(NumericVector &theta, NumericVector &r, double step_size,  
              IntegerVector group,
              IntegerVector state0,
              IntegerVector state1,
              NumericVector dt,
              NumericVector count,
              NumericMatrix cov) {
  // r <- r + (eps/2) * grad(theta)
  NumericVector g = grad_loglik(theta, group, state0, state1, dt, count, cov);
  
  for (int i = 0; i < r.size(); ++i) r[i] += 0.5 * step_size * g[i];
  // theta <- theta + eps * r
  for (int i = 0; i < theta.size(); ++i) theta[i] += step_size * r[i];
  
  // r <- r + (eps/2) * grad(theta_new)
  g = grad_loglik(theta, group, state0, state1, dt, count, cov);
  for (int i = 0; i < r.size(); ++i) r[i] += 0.5 * step_size * g[i];
}



// ----------------------------
// Hamiltonian H = U + K
// ----------------------------
double hamiltonian(const NumericVector &theta, const NumericVector &r,
                   IntegerVector group,
                   IntegerVector state0,
                   IntegerVector state1,
                   NumericVector dt,
                   NumericVector count,
                   NumericMatrix cov) {
  double U = -sumLoglikPost(theta, group, state0, state1, dt, count, cov);
  double K = 0.0;
  for (int i = 0; i < r.size(); ++i) K += 0.5 * r[i] * r[i];
  return U + K;
}



// ----------------------------
// Stop criterion (U-turn)
// ----------------------------
bool stop_criterion(const NumericVector &theta_minus, const NumericVector &theta_plus,
                    const NumericVector &r_minus,    const NumericVector &r_plus) {
  NumericVector diff = clone(theta_plus);
  for (int i = 0; i < diff.size(); ++i) diff[i] -= theta_minus[i];
  
  // dot products
  double d1 = 0.0, d2 = 0.0;
  for (int i = 0; i < diff.size(); ++i) {
    d1 += diff[i] * r_minus[i];
    d2 += diff[i] * r_plus[i];
  }
  return (d1 < 0.0) || (d2 < 0.0);
}



// ----------------------------
// Recursive buildTree (using internal step_size in leapfrog)
// ----------------------------
List buildTree(const NumericVector &theta, const NumericVector &r, double step_size,  
               double u, int v, int j,
               IntegerVector group,
               IntegerVector state0,
               IntegerVector state1,
               NumericVector dt,
               NumericVector count,
               NumericMatrix cov,
               const NumericVector &theta0, double H0) {
  
  if (j == 0) {
    // ---- Base case: one leapfrog step ----
    NumericVector theta_new = clone(theta);
    NumericVector r_new     = clone(r);
    
    leapfrog(theta_new, r_new, step_size, group, state0, state1, dt, count, cov);
    
    double H_new = hamiltonian(theta_new, r_new, group, state0, state1, dt, count, cov);
    double logu  = std::log(u);
    
    bool valid = (logu + H_new <= 0);  // within slice
    bool stop  = (logu + H_new > 1000 || !std::isfinite(H_new));
    
    int n_valid = valid ? 1 : 0;
    double alpha = std::min(1.0, std::exp(H0 - H_new));
    int n_alpha  = 1;
    
    return List::create(
      _["theta_minus"] = theta_new,
      _["r_minus"]     = r_new,
      _["theta_plus"]  = theta_new,
      _["r_plus"]      = r_new,
      _["theta_prime"] = theta_new,
      _["n_valid"]     = n_valid,
      _["stop"]        = !stop,
      _["alpha"]       = alpha,
      _["n_alpha"]     = n_alpha
    );
    
  } else {
    // ---- Recursive case ----
    List left = buildTree(theta, r, step_size, u, v, j - 1,
                          group, state0, state1, dt, count, cov, theta0, H0);
    
    if (!as<bool>(left["stop"])) return left;
    
    NumericVector theta_minus = as<NumericVector>(left["theta_minus"]);
    NumericVector r_minus     = as<NumericVector>(left["r_minus"]);
    NumericVector theta_plus  = as<NumericVector>(left["theta_plus"]);
    NumericVector r_plus      = as<NumericVector>(left["r_plus"]);
    
    List right;
    if (v == -1) {
      right = buildTree(theta_minus, r_minus, step_size, u, v, j - 1,
                        group, state0, state1, dt, count, cov, theta0, H0);
      theta_minus = as<NumericVector>(right["theta_minus"]);
      r_minus     = as<NumericVector>(right["r_minus"]);
    } else {
      right = buildTree(theta_plus, r_plus, step_size, u, v, j - 1,
                        group, state0, state1, dt, count, cov, theta0, H0);
      theta_plus = as<NumericVector>(right["theta_plus"]);
      r_plus     = as<NumericVector>(right["r_plus"]);
    }
    
    int n_left  = as<int>(left["n_valid"]);
    int n_right = as<int>(right["n_valid"]);
    int n_tot   = n_left + n_right;
    
    NumericVector theta_prime;
    if (n_tot > 0 && R::runif(0, 1) < (double)n_right / n_tot)
      theta_prime = as<NumericVector>(right["theta_prime"]);
    else
      theta_prime = as<NumericVector>(left["theta_prime"]);
    
    bool stop = as<bool>(right["stop"]) &&
      !stop_criterion(theta_minus, theta_plus, r_minus, r_plus);
      
      double alpha = as<double>(left["alpha"]) + as<double>(right["alpha"]);
      int n_alpha  = as<int>(left["n_alpha"])  + as<int>(right["n_alpha"]);
      
      return List::create(
        _["theta_minus"] = theta_minus,
        _["r_minus"]     = r_minus,
        _["theta_plus"]  = theta_plus,
        _["r_plus"]      = r_plus,
        _["theta_prime"] = theta_prime,
        _["n_valid"]     = n_tot,
        _["stop"]        = stop,
        _["alpha"]       = alpha,
        _["n_alpha"]     = n_alpha
      );
  }
}


// NUTS sampler
// [[Rcpp::export]]
NumericMatrix nuts_sampler(NumericVector init, int n_iter,
                           IntegerVector group,
                           IntegerVector state0, IntegerVector state1,
                           NumericVector dt, NumericVector count,
                           NumericMatrix cov, int max_depth = 5,
                           double step_size = 0.001) {
  
  int d = init.size();
  NumericMatrix chain(n_iter, d);
  NumericVector theta = clone(init);
  
  double alpha_sum = 0.0;
  int n_alpha_sum  = 0;
  
  NumericVector param_accept(d, 0.0), param_propose(d, 0.0);
  
  for (int m = 0; m < n_iter; ++m) {
    Rcpp::Rcout << "Iteration: " << (m + 1) << std::endl;
    
    // --- sample momentum ---
    NumericVector r(d);
    for (int i = 0; i < d; ++i) r[i] = R::rnorm(0.0, 1.0);
    
    // --- initial Hamiltonian and slice variable ---
    double H0   = hamiltonian(theta, r, group, state0, state1, dt, count, cov);
    double u = R::runif(0.0, std::exp(-H0));
    
    // --- initialize tree ---
    NumericVector theta_minus = clone(theta), theta_plus = clone(theta);
    NumericVector r_minus     = clone(r),     r_plus     = clone(r);
    NumericVector theta_prime = clone(theta);
    int    n_valid = 1;
    bool   s_cont  = true;
    
    double alpha_iter = 0.0;
    int    n_alpha_iter = 0;
    
    for (int j = 0; j < max_depth && s_cont; ++j) {
      int v = (R::runif(0.0, 1.0) < 0.5) ? -1 : 1;
      
      List tree;
      if (v == -1) {
        tree = buildTree(theta_minus, r_minus, step_size, u, v, j,
                         group, state0, state1, dt, count, cov, theta, H0);
        theta_minus = tree["theta_minus"];
        r_minus     = tree["r_minus"];
      } else {
        tree = buildTree(theta_plus, r_plus, step_size, u, v, j,
                         group, state0, state1, dt, count, cov, theta, H0);
        theta_plus  = tree["theta_plus"];
        r_plus      = tree["r_plus"];
      }
      
      // combine samples
      if (as<bool>(tree["stop"])) {
        int n_new = as<int>(tree["n_valid"]);
        if (n_new > 0 && R::runif(0.0, 1.0) < ((double)n_new / (n_valid + n_new))) {
          theta_prime = as<NumericVector>(tree["theta_prime"]);
        }
        n_valid += n_new;
      }
      
      alpha_iter   += as<double>(tree["alpha"]);
      n_alpha_iter += as<int>(tree["n_alpha"]);
      
      s_cont = as<bool>(tree["stop"]) &&
        !stop_criterion(theta_minus, theta_plus, r_minus, r_plus);
    }
    
    // --- acceptance stats ---
    alpha_sum   += alpha_iter;
    n_alpha_sum += std::max(1, n_alpha_iter);
    
    // --- parameter movement bookkeeping ---
    for (int j = 0; j < d; ++j) {
      if (theta_prime[j] != theta[j]) param_accept[j] += 1.0;
      param_propose[j] += 1.0;
    }
    
    theta = theta_prime;
    
    // Print the new parameter vector
    Rcpp::Rcout << "  theta: ";
    for (int j = 0; j < theta.size(); ++j)
      Rcpp::Rcout << theta[j] << " ";
    Rcpp::Rcout << std::endl;
    
    for (int j = 0; j < d; ++j) chain(m, j) = theta[j];
    
    
    for (int j = 0; j < d; ++j) chain(m, j) = theta[j];
    
    if ((m + 1) % 50 == 0) {
      double acc_rate = alpha_sum / n_alpha_sum;
      Rcpp::Rcout << "Average acceptance rate: " << acc_rate << "\nParam move rates: ";
      for (int j = 0; j < d; ++j)
        Rcpp::Rcout << (param_accept[j] / std::max(1.0, param_propose[j])) << " ";
      Rcpp::Rcout << std::endl;
    }
  }
  
  Rcpp::Rcout << "Final average acceptance rate: " << (alpha_sum / n_alpha_sum) << std::endl;
  Rcpp::Rcout << "Final parameter move rates: ";
  for (int j = 0; j < d; ++j)
    Rcpp::Rcout << (param_accept[j] / std::max(1.0, param_propose[j])) << " ";
  Rcpp::Rcout << std::endl;
  
  return chain;
}
